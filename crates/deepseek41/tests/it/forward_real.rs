// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: on the RELEASE's weights, the text forward reproduces the reference
//! (`tools/goldens/deepseek41_dump_reference_real.py`: the checkpoint's own `inference/` modules, fp32 activations,
//! weights read per tensor) for every stage tap of every layer, in both runs (fp32 activations, and every reference
//! fake-quant on), from token ids: the prefill of the text scenario, then each teacher-forced decode step. Two goldens:
//! the first 4 layers (`golden/deepseek41-real`; the truncated stack's final collapse, norm and head run on the last
//! layer's output on both sides), and the whole model, all 40 layers and the release's own head
//! (`golden/deepseek41-full`). The logits and greedy token are compared too.
//!
//! The model is opened, never loaded whole, and runs on one device with its activations and caches resident there: the
//! shards are mapped, each layer's dense weights decoded and uploaded when it runs (and dropped after it, unless a
//! resident budget keeps them), routed experts decoded and uploaded only when the router selects them, Engram rows
//! read row by row. The whole-model test also runs the scenario without taps (nothing read back but the routing
//! gates and the logits) once streaming every layer and then with the device's free memory planned between kept layer
//! weights and a routed-expert cache (each eviction policy, and the page-cache reads beside the direct ones), followed
//! by greedy decode steps past the goldens, and prints the time per prefill and decode token, the checkpoint bytes
//! decoded per token, the bytes the process asked the file system for and read from storage, the expert cache's hits,
//! the peak host resident set and the peak device memory.
//!
//! Tolerance, fp32 run. The weights are the stored fp8/fp4/bf16 values decoded exactly on both sides and the
//! activations are f32 on both sides; what differs is f32 reduction order (GEMMs over up to 32,768 inputs, the
//! reference's blocked fp8/fp4 GEMM stand-in against brain's device GEMMs), compounded through the layers.
//! Every non-exact tap is held to `max |got - want| <= TOL_FP32 * max(1, max |want|)`; router choices, index lists,
//! candidate masks, hash ids and the greedy token exactly (4 layers). Over all 40 layers a router row whose margin is
//! within that noise can choose another expert, and the reference does so to itself under the same noise, so there the
//! fp32 run is held to the reference's own perturbed envelope like the quant run (below), lists exact.
//!
//! Tolerance, quant run. Every activation passes e4m3 (1x32) or e2m1 quantizers; an input within the f32 reduction
//! noise of a rounding midpoint takes the neighbouring code on one side (up to 1/8 of the element in e4m3, 1/3 of a
//! block's maximum in e2m1), and a router row whose margin is that small may pick another expert. A single
//! flip is far larger than the f32 noise that causes it, so the quant run is measured against the reference's own
//! sensitivity: the same dump with its embedding output moved by up to 32 f32 ulps (`perturbed/`, the dumper's
//! `--perturb-ulps 32`, noise the size of brain's own deviation in the fp32 run; at 1 ulp nothing flips) deviates from
//! itself as brain does (4 layers: 21 of 100 router rows with another expert set on both sides; logits cosine 0.984
//! against brain's 0.986). So the quant run is held to that envelope: per tap family,
//! the worst error and `1 - cosine` at most `ENVELOPE_FACTOR` times the perturbed reference's (floors `TOL_FP32` and
//! 1e-6), router rows with another expert set at most `ENVELOPE_FACTOR` times the perturbed reference's (each printed
//! with the reference's margin), routing weights compared where the same experts were chosen, index lists, masks and
//! hash ids exactly (over all 40 layers: until a router has chosen other experts, reported after), and a different greedy token only where the reference's top-2
//! margin is within twice the logits' deviation. Without the perturbed goldens the quant run's continuous taps are
//! reported, not gated (a visible skip).
//!
//! One twin is one sample of a chaotic process, and a family's figure is an extreme over up to 240 taps of a few elements
//! (`hc_attn.post` has 4, `hc_ffn.comb` 16), so it moves by up to 6x between seeds: over all 40 layers the reference
//! gated against one other twin by these rules fails in 9 of 20 ordered pairs of 5 twins (`decode.0/layers.39.hc_ffn.comb`
//! at 4.1x and 5.9x, the family brain was failed on). So the quant run's envelope is taken over every twin the goldens
//! hold: `perturbed/` and each `perturbed-s<seed>/` beside it (the dumper's `--perturb-seed`, quant run only), per family
//! the largest deviation and smallest cosine any twin shows, in router rows the most any twin differs by (knowledge 653).
//! Leaving any one of the 5 twins out and gating it against the other 4 passes all 5. The fp32 run keeps `perturbed/`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use checkpoint::safetensors::StTensor;
use deepseek41::forward::{kernels, BatchSeq, ExpertEviction, Model, Numerics};
use deepseek41::weights::{Reads, Weights};
use deepseek41::Deepseek41Config;
use gpu_core::Gpu;

use crate::fixture::RELEASE;
use crate::forward::{family, sorted_gate, Report};

const DUMPER: &str = "tools/goldens/deepseek41_dump_reference_real.py";
/// fp32 run: every non-exact tap, `max |got - want| / max(1, max |want|)`.
const TOL_FP32: f32 = 1e-3;
/// quant run: how far past the reference's own perturbed envelope brain may be, per tap family (max error, 1 - cosine)
/// and in router rows with another expert set. The envelope is a sample of a chaotic process, so a family's figure
/// varies between samples: 4 layers, one twin, worst ratio 2.1 (`layers.3.hc_attn.comb`, 1 - cosine), median about 1;
/// 40 layers, a family's `1 - cosine` varies up to 5.9 times over 5 seeds (median 1.6 times), hence the envelope over every twin.
const ENVELOPE_FACTOR: f64 = 4.0;
/// Greedy decode steps the timing runs take past the goldens' phases, so the expert cache is measured over more than
/// six steps.
pub(crate) const GREEDY_STEPS: usize = 24;

/// The gap between the `k`-th and `k+1`-th largest of `row`.
fn margin(row: &[f32], k: usize) -> f32 {
    let mut v = row.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[k - 1] - v[k]
}

/// The golden value of tap `name` in `phase`: the router's choices ordered by expert as the forward reports them.
fn want_of(taps: &HashMap<String, StTensor>, phase: &str, name: &str) -> Option<Vec<f32>> {
    if let Some(base) = name.strip_suffix(".indices_sorted") {
        sorted_gate(taps, &format!("{phase}/{base}")).map(|p| p.0)
    } else if let Some(base) = name.strip_suffix(".weights_sorted") {
        sorted_gate(taps, &format!("{phase}/{base}")).map(|p| p.1)
    } else {
        taps.get(&format!("{phase}/{name}")).map(|t| t.data.clone())
    }
}

/// Router rows (of `k`) that differ between `got` and `want`; the routing weights of those rows are replaced by the
/// reference's in `got_w`, so the weights compare only where the same experts were chosen.
fn router_rows(got: &[f32], want: &[f32], got_w: &mut [f32], want_w: &[f32], k: usize) -> Vec<usize> {
    let rows: Vec<usize> = (0..want.len() / k).filter(|&r| got.get(r * k..(r + 1) * k) != want.get(r * k..(r + 1) * k)).collect();
    for &r in &rows {
        got_w[r * k..(r + 1) * k].copy_from_slice(&want_w[r * k..(r + 1) * k]);
    }
    rows
}

pub(crate) fn gib(b: u64) -> f64 {
    b as f64 / f64::from(1u32 << 30)
}

/// `/proc/self/io` field `key`, 0 where it is not available: `read_bytes` is what the process read from storage
/// through the page cache (its misses, mapped shards and readahead included), `rchar` what its read calls returned
/// (direct reads included, page faults not).
pub(crate) fn proc_io(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/io").ok().and_then(|s| s.lines().find_map(|l| l.strip_prefix(key).and_then(|v| v.strip_prefix(':')).and_then(|v| v.trim().parse().ok()))).unwrap_or(0)
}

/// What the device has free for this process to plan with now: the driver's free bytes, read live
/// (`Gpu::max_buffer_bytes`), plus what this process's allocator holds released; `None` where the backend accounts no
/// allocations. No estimated headroom: a plan keeps the working set it measured free beside what it places.
pub(crate) fn device_available(g: &Gpu) -> Option<u64> {
    let usage = g.memory_usage()?;
    let free = g.max_buffer_bytes();
    (free > 0).then(|| free + usage.reserved.saturating_sub(usage.live))
}

/// What the host has free for this process now: the kernel's `MemAvailable`, bounded by this process's memory cgroup
/// (`memauth::HostProbe`); `None` where nothing measures it.
pub(crate) fn host_available() -> Option<u64> {
    use memauth::PoolProbe;
    let pool = memauth::PoolId(0);
    let v = memauth::HostProbe::new(pool).available(pool);
    (v > 0).then_some(v)
}

/// The release in the model store: its directory, configuration and Engram vocabulary; `None` (a visible skip) when
/// absent.
pub(crate) struct Release {
    pub(crate) ckpt: PathBuf,
    pub(crate) cfg: Deepseek41Config,
    pub(crate) vocab: Vec<u32>,
}

pub(crate) fn release() -> Option<Release> {
    let ckpt = brain_testutil::model_dir(RELEASE).unwrap_or_default();
    if !Path::new(&ckpt).join("model.safetensors.index.json").is_file() {
        brain_testutil::skip(&format!("{RELEASE} is not in the model store (no {ckpt}/model.safetensors.index.json); `brain pull {RELEASE}` fetches it"));
        return None;
    }
    let ckpt = PathBuf::from(ckpt);
    let cfg = Deepseek41Config::from_dir(&ckpt).unwrap_or_else(|e| panic!("{e}"));
    let vocab = data::engram_vocab::compressed_vocab(&std::fs::read_to_string(ckpt.join("tokenizer.json")).expect("tokenizer.json")).expect("compressed vocabulary").map;
    Some(Release { ckpt, cfg, vocab })
}

/// The goldens under `rel` and the number of layers they cover, or `None` (a visible skip) when absent or recorded
/// for another configuration.
pub(crate) fn goldens(r: &Release, rel: &str) -> Option<(PathBuf, usize)> {
    let dir = brain_testutil::testdata_path(rel);
    let src = brain_testutil::golden::Source::open(&dir, DUMPER)?;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let layers = manifest["layers"].as_u64().expect("manifest: layers") as usize;
    src.require(&[("dim", i64::from(r.cfg.dim)), ("n_layers", layers as i64), ("n_routed_experts", i64::from(r.cfg.experts))]).then_some((dir, layers))
}

/// The phases a golden file records, in order, with their token ids.
pub(crate) fn phases(taps: &HashMap<String, StTensor>) -> Vec<(String, Vec<u32>)> {
    let mut v = vec!["prefill".to_string()];
    v.extend((0..).map(|k| format!("decode.{k}")).take_while(|p| taps.contains_key(&format!("{p}/tokens"))));
    v.into_iter().map(|p| {
        let t = taps[&format!("{p}/tokens")].data.iter().map(|&v| v as u32).collect();
        (p, t)
    }).collect()
}

/// The reference's perturbed twins of run `mode` under `dir`: `perturbed/` (the dumper's default seed), and with `seeds`
/// every `perturbed-s<seed>/` beside it, each `(label, golden file)`. A twin's manifest must record the same perturbation
/// size and layers as `perturbed/`'s and a seed of its own (a copy of one twin would narrow the spread it measures).
fn twins(dir: &Path, mode: &str, seeds: bool) -> Vec<(String, PathBuf)> {
    let manifest = |d: &Path| -> Option<serde_json::Value> { std::fs::read(d.join("manifest.json")).ok().map(|b| serde_json::from_slice(&b).unwrap_or_else(|e| panic!("{}: {e}", d.display()))) };
    let base = dir.join("perturbed");
    if !base.join(mode).join("text.safetensors").is_file() {
        return Vec::new();
    }
    let mut out = vec![("perturbed".to_string(), base.join(mode).join("text.safetensors"))];
    if !seeds {
        return out;
    }
    let m0 = manifest(&base).unwrap_or_else(|| panic!("{}: no manifest.json", base.display()));
    let mut seen = vec![m0["seeds"]["perturbation"].clone()];
    let mut more: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.strip_prefix("perturbed-s").is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))).collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .filter(|n| dir.join(n).join(mode).join("text.safetensors").is_file())
        .map(|n| (n.clone(), dir.join(&n).join(mode).join("text.safetensors")))
        .collect();
    more.sort();
    for (label, path) in more {
        let d = dir.join(&label);
        let m = manifest(&d).unwrap_or_else(|| panic!("{}: no manifest.json", d.display()));
        for key in ["perturb_ulps", "layers", "evict_experts"] {
            assert_eq!(m[key], m0[key], "{}: {key} differs from perturbed/'s", d.display());
        }
        let seed = m["seeds"]["perturbation"].clone();
        assert_eq!(seed.to_string(), label["perturbed-s".len()..], "{}: its manifest records seed {seed}", d.display());
        assert!(!seen.contains(&seed), "{}: seed {seed} already sampled", d.display());
        seen.push(seed);
        out.push((label, path));
    }
    out
}

/// A tap family and phase kind, as [`Report`] keys them.
type Key = (String, &'static str);

/// The reference's deviation from itself over its perturbed twins ([`twins`]), per tap family: the largest worst error and
/// the smallest cosine any twin shows, and each twin's own figures (printed as the spread, with how many twins brain's
/// figure exceeds).
struct Envelope {
    worst: BTreeMap<Key, f32>,
    cos: BTreeMap<Key, f64>,
    each: Vec<(BTreeMap<Key, f32>, BTreeMap<Key, f64>)>,
}

impl Envelope {
    fn over(reports: &[Report]) -> Envelope {
        let mut env = Envelope { worst: BTreeMap::new(), cos: BTreeMap::new(), each: Vec::new() };
        for r in reports {
            let w: BTreeMap<Key, f32> = r.worst.iter().map(|(k, v)| (k.clone(), v.0)).collect();
            let c: BTreeMap<Key, f64> = r.cos.iter().map(|(k, v)| (k.clone(), v.0)).collect();
            for (k, v) in &w {
                let e = env.worst.entry(k.clone()).or_insert(0.0);
                *e = e.max(*v);
            }
            for (k, v) in &c {
                let e = env.cos.entry(k.clone()).or_insert(2.0);
                *e = e.min(*v);
            }
            env.each.push((w, c));
        }
        env
    }

    /// With more than one twin: each twin's `1 - cosine` (smallest to largest) and how many of them brain's `1 - c`
    /// exceeds.
    fn spread(&self, key: &Key, c: f64) -> String {
        if self.each.len() < 2 {
            return String::new();
        }
        let mut v: Vec<f64> = self.each.iter().filter_map(|(_, cs)| cs.get(key).map(|x| 1.0 - x)).collect();
        v.sort_by(f64::total_cmp);
        let past = v.iter().filter(|&&x| 1.0 - c > x).count();
        format!(" | twins 1-cos [{}], brain past {past} of {}", v.iter().map(|x| format!("{x:.2e}")).collect::<Vec<_>>().join(" "), v.len())
    }
}

/// Both runs of the scenario with every tap compared against the goldens in `dir` (the module doc's gates).
/// `fp32_envelope` (the whole model): the fp32 run's router rows and continuous taps are held to the perturbed
/// reference's envelope instead of exactly / to `TOL_FP32`, and in both runs an index list or mask is compared exactly
/// only until a router has chosen other experts (after that it is reported). `reuse`: run both on this model (its
/// numerics set per run, a fresh sequence each), else open a model per run.
pub(crate) fn parity<'g>(r: &Release, g: &'g Gpu, dir: &Path, layers: usize, fp32_envelope: bool, reuse: Option<&Model<'g>>) {
    let k = r.cfg.top_k as usize;
    for (mode, numerics) in [("fp32", Numerics::Fp32), ("quant", Numerics::Quant)] {
        let path = dir.join(format!("{mode}/text.safetensors"));
        if !path.is_file() {
            brain_testutil::skip(&format!("{}: absent (run {DUMPER})", path.display()));
            continue;
        }
        let taps = brain_testutil::parity::load(&path);
        let quant = numerics == Numerics::Quant;
        // the reference against itself with its embedding moved by up to 32 f32 ulps (`--perturb-ulps 32`): `perturbed/`,
        // and under quant every further seed's twin (`perturbed-s<seed>/`, [`twins`])
        let perturbed_path = dir.join(format!("perturbed/{mode}/text.safetensors"));
        let twins: Vec<(String, HashMap<String, StTensor>)> = twins(dir, mode, quant).into_iter().map(|(label, p)| (label, brain_testutil::parity::load(&p))).collect();
        let enveloped = quant || fp32_envelope;
        let mut report = Report::new(if enveloped { f32::INFINITY } else { TOL_FP32 });
        let mut envelopes: Vec<Report> = twins.iter().map(|_| Report::new(f32::INFINITY)).collect();
        let (mut router_total, mut router_diff) = (0usize, Vec::new());
        let mut envelope_router_diffs = vec![0usize; twins.len()];
        // which routing differs upstream of a list: an index list or mask downstream of a router row that chose
        // other experts is compared exactly only where every router so far agreed
        let mut routed_apart = false;
        let mut list_diff = Vec::new();

        brain_testutil::reset_peak_rss();
        g.reset_memory_peak();
        let rss0 = brain_testutil::rss_bytes();
        let t0 = Instant::now();
        let opened;
        let model = match reuse {
            Some(m) => {
                m.set_numerics(numerics);
                m
            }
            None => {
                let w = Weights::open(&r.ckpt, &r.cfg).unwrap_or_else(|e| panic!("{e}"));
                opened = Model::new(g, r.cfg.clone(), w, r.vocab.clone(), numerics, layers).unwrap_or_else(|e| panic!("{e}"));
                &opened
            }
        };
        let t_open = t0.elapsed().as_secs_f64();
        let phases = phases(&taps);
        let mut cache = model.cache(phases.iter().map(|p| p.1.len()).sum());
        let (mut min_margin, mut min_at) = (f32::INFINITY, String::new());
        let mut times = Vec::new();
        for (phase, tokens) in &phases {
            // compared as they arrive (a whole-model phase taps gigabytes); a router's choices are kept for its weights
            let mut indices: HashMap<String, Vec<f32>> = HashMap::new();
            let mut see = |name: &str, v: &[f32]| {
                let Some(want) = want_of(&taps, phase, name) else { return };
                if let Some(base) = name.strip_suffix(".gate.indices_sorted") {
                    indices.insert(base.to_string(), v.to_vec());
                    return; // counted with the weights below
                }
                let mut v = v.to_vec();
                if let Some(base) = name.strip_suffix(".gate.weights_sorted") {
                    // compared where the same experts were chosen; the choices themselves here
                    let gi = &indices[base];
                    let wi = want_of(&taps, phase, &format!("{base}.gate.indices_sorted")).unwrap();
                    let diff = router_rows(gi, &wi, &mut v, &want, k);
                    router_total += wi.len() / k;
                    let bs = &taps[&format!("{phase}/{base}.gate.biased_scores")];
                    let ne = *bs.shape.last().unwrap();
                    for (row, scores) in bs.data.chunks(ne).enumerate() {
                        let m = margin(scores, k);
                        if m < min_margin {
                            (min_margin, min_at) = (m, format!("{phase}/{base} row {row}"));
                        }
                        if diff.contains(&row) {
                            router_diff.push(format!("{phase}/{base} row {row}: {:?} vs the reference's {:?}, its margin {m:.3e}", &gi[row * k..(row + 1) * k], &wi[row * k..(row + 1) * k]));
                        }
                    }
                    routed_apart |= !diff.is_empty();
                    for (((_, re), envelope), d) in twins.iter().zip(envelopes.iter_mut()).zip(envelope_router_diffs.iter_mut()) {
                        let (ri, mut rw) = (want_of(re, phase, &format!("{base}.gate.indices_sorted")).unwrap(), want_of(re, phase, name).unwrap());
                        *d += router_rows(&ri, &wi, &mut rw, &want, k).len();
                        envelope.see(phase, name, &rw, &want);
                    }
                    report.see(phase, name, &v, &want);
                    return;
                }
                let exact = crate::forward::EXACT.iter().any(|e| name.ends_with(e));
                if exact && fp32_envelope && routed_apart && !name.contains("hash") {
                    // a list downstream of other experts: reported, not gated
                    if v != want {
                        list_diff.push(format!("{phase}/{name}"));
                    }
                    return;
                }
                report.see(phase, name, &v, &want);
                for ((_, re), envelope) in twins.iter().zip(envelopes.iter_mut()) {
                    if let Some(rv) = want_of(re, phase, name) {
                        envelope.see(phase, name, &rv, &want);
                    }
                }
            };
            let t1 = Instant::now();
            let logits = model.forward(&mut cache, tokens, Some(&mut see)).unwrap_or_else(|e| panic!("{mode} {phase}: {e}"));
            times.push((phase.clone(), t1.elapsed().as_secs_f64()));
            let want_logits = &taps[&format!("{phase}/logits")].data;
            let arg = model::hostmath::argmax_row(&logits) as usize;
            let want_id = taps[&format!("{phase}/output_ids")].data[0] as usize;
            let m = margin(want_logits, 1);
            let dev = logits.iter().zip(want_logits).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            if arg != want_id {
                // a flip is accepted under the envelope only where the logits' own deviation explains it
                let msg = format!("{phase}: greedy token {arg}, the reference {want_id} (its top-2 margin {m:.3e}, max |dlogit| {dev:.3e})");
                println!("  {mode}: {msg}");
                if !enveloped || m > 2.0 * dev {
                    report.failures.push(msg);
                }
            }
        }
        let rss_peak = brain_testutil::peak_rss_bytes();
        let devmem = g.memory_usage();
        println!("{mode}: {layers} layers, {} taps compared over {} phases", report.compared, phases.len());
        println!("  {mode}: open + wire {t_open:.1} s; forward with taps {:?} s", times.iter().map(|(p, t)| format!("{p} {t:.1}")).collect::<Vec<_>>());
        println!(
            "  {mode}: host peak RSS {:.1} GiB (start {:.1} GiB, decoded weights kept {:.1} GiB); device peak live {}",
            gib(rss_peak),
            gib(rss0),
            gib(model.w.kept_bytes()),
            devmem.map_or("not accounted".to_string(), |u| format!("{:.2} GiB", gib(u.peak_live)))
        );
        println!("  {mode}: smallest router margin {min_margin:.3e} at {min_at}");
        // the envelope: per family the largest deviation and smallest cosine over the twins, in router rows their most
        let envelope = Envelope::over(&envelopes);
        let envelope_router_diff = envelope_router_diffs.iter().copied().max().unwrap_or(0);
        println!(
            "  {mode}: router rows with another expert set: {} of {router_total} (the reference against itself perturbed: {})",
            router_diff.len(),
            if !twins.is_empty() { twins.iter().zip(&envelope_router_diffs).map(|((l, _), d)| format!("{d} ({l})")).collect::<Vec<_>>().join(", ") } else { "not recorded".into() }
        );
        for d in router_diff.iter().take(40) {
            println!("    {d}");
        }
        if !list_diff.is_empty() {
            println!("  {mode}: {} index lists / masks differ downstream of other routing (not gated), first {:?}", list_diff.len(), &list_diff[..list_diff.len().min(4)]);
        }
        for (key, (e, at)) in &report.worst {
            let (c, _) = report.cos.get(key).cloned().unwrap_or((1.0, String::new()));
            let env = match (envelope.worst.get(key), envelope.cos.get(key)) {
                (Some(ee), Some(ec)) => format!(" | reference perturbed: {ee:.3e}, cos {ec:.7}{}", envelope.spread(key, c)),
                (Some(ee), None) => format!(" | reference perturbed: {ee:.3e}"),
                _ => String::new(),
            };
            println!("  {mode} {:<7} {:<44} worst {e:.3e} cos {c:.7} at {at}{env}", key.1, key.0);
        }
        let compared: BTreeSet<String> = report.worst.keys().map(|k| k.0.clone()).collect();
        let missing: BTreeSet<String> = taps.keys().filter(|k| k.starts_with("prefill/") || k.starts_with("decode.")).map(|k| family(k.split_once('/').unwrap().1)).filter(|f| !compared.contains(f)).collect();
        println!("  {mode}: golden tap families not compared: {missing:?}");
        if enveloped {
            if twins.is_empty() {
                brain_testutil::skip(&format!("{}: absent, so the {mode} run's continuous taps and router rows are not gated (run {DUMPER} --perturb-ulps 32 --out <dir>/perturbed)", perturbed_path.display()));
            } else {
                assert!(router_diff.len() as f64 <= ENVELOPE_FACTOR * envelope_router_diff.max(1) as f64, "{mode}: {} of {router_total} router rows differ, the perturbed reference {envelope_router_diff}", router_diff.len());
                for (key, (e, at)) in &report.worst {
                    let Some(&ee) = envelope.worst.get(key) else { continue };
                    let (c, ec) = (report.cos.get(key).map_or(1.0, |v| v.0), envelope.cos.get(key).copied().unwrap_or(1.0));
                    if f64::from(*e) > ENVELOPE_FACTOR * f64::from(ee).max(f64::from(TOL_FP32)) || 1.0 - c > ENVELOPE_FACTOR * (1.0 - ec).max(1e-6) {
                        report.failures.push(format!("{at}: worst {e:.3e} cos {c:.7}, past {ENVELOPE_FACTOR} x the perturbed reference's {ee:.3e} cos {ec:.7} (over {} twins)", twins.len()));
                    }
                }
            }
        } else {
            assert!(router_diff.is_empty(), "{mode}: router rows differ: {router_diff:?}");
        }
        assert!(report.failures.is_empty(), "{mode}: {} failures, first: {:?}", report.failures.len(), &report.failures[..report.failures.len().min(12)]);
    }
}

/// How a timing run keeps weights on the device.
enum Plan {
    /// Every layer and every selected expert read from storage on every call.
    Streamed,
    /// The device's free memory ([`device_available`], measured once the model and its cache exist) less `reserve`
    /// (the streamed run's peak: the working set of a call) for kept layer weights first, the rest for the expert
    /// cache evicting by the policy given; with `host_reserve`, the Engram tables kept in host memory as far as the
    /// host's measured free memory less `host_reserve` (the streamed run's peak resident set) holds them.
    Planned { reserve: u64, eviction: ExpertEviction, host_reserve: Option<u64> },
}

/// The scenario without taps (the served shape: only the routing gates and the logits read back), quant numerics,
/// stored bytes read as `reads` says and weights kept as `plan` says, then `extra` greedy decode steps past the
/// goldens: per phase the time, the checkpoint bytes decoded, the bytes asked of the file system and read from
/// storage, the expert cache's hits; the greedy tokens against the reference's. Returns the device peak.
#[allow(clippy::too_many_arguments)]
fn timing(r: &Release, g: &Gpu, layers: usize, phases: &[(String, Vec<u32>)], want_ids: &[usize], reads: Reads, plan: Plan, extra: usize, label: &str) -> u64 {
    brain_testutil::reset_peak_rss();
    g.reset_memory_peak();
    let w = Weights::open_with(&r.ckpt, &r.cfg, reads).unwrap_or_else(|e| panic!("{e}"));
    let model = Model::new(g, r.cfg.clone(), w, r.vocab.clone(), Numerics::Quant, layers).unwrap_or_else(|e| panic!("{e}"));
    let mut cache = model.cache(phases.iter().map(|p| p.1.len()).sum::<usize>() + extra);
    let plan_text = match plan {
        Plan::Streamed => "streamed".to_string(),
        Plan::Planned { reserve, eviction, host_reserve } => {
            let engram = match host_reserve {
                Some(hr) => {
                    let host = host_available().unwrap_or(0);
                    let t0 = Instant::now();
                    let (n, b) = model.hold_engram_tables(host.saturating_sub(hr)).unwrap_or_else(|e| panic!("{label}: {e}"));
                    format!("; host available {:.1} GiB: Engram tables held {n} ({:.1} of {:.1} GiB) in {:.1} s", gib(host), gib(b), gib(model.engram_table_bytes()), t0.elapsed().as_secs_f64())
                }
                None => String::new(),
            };
            let Some(avail) = device_available(g) else {
                brain_testutil::skip(&format!("{label}: the device's free memory is not measurable here, so there is nothing to plan with"));
                return 0;
            };
            let room = avail.saturating_sub(reserve);
            let dense = model.dense_resident_bytes().min(room);
            let experts = room - dense;
            model.set_resident_budget(dense);
            model.set_expert_cache(experts, eviction);
            format!(
                "device available {:.1} GiB, reserve {:.1} GiB: layer weights {:.1} GiB (all need {:.1} GiB), expert cache {:.1} GiB ({} experts of {:.1} MB, {eviction:?}){engram}",
                gib(avail),
                gib(reserve),
                gib(dense),
                gib(model.dense_resident_bytes()),
                gib(experts),
                experts / model.expert_bytes().max(1),
                model.expert_bytes() as f64 / 1e6
            )
        }
    };
    let mut rows = Vec::new();
    let mut agree = 0;
    let mut steps: Vec<(String, Vec<u32>, Option<usize>)> = phases.iter().zip(want_ids).map(|((p, t), &w)| (p.clone(), t.clone(), Some(w))).collect();
    let (mut decode_t, mut decode_n, mut decode_io, mut decode_req) = (0.0, 0usize, 0u64, 0u64);
    let mut i = 0;
    while i < steps.len() {
        let (phase, tokens, want) = steps[i].clone();
        model.reset_expert_cache_stats();
        let (b0, req0, io0, rc0, t0) = (model.w.bytes_read(), model.w.bytes_requested(), proc_io("read_bytes"), proc_io("rchar"), Instant::now());
        let logits = model.forward(&mut cache, &tokens, None).unwrap_or_else(|e| panic!("{label} {phase}: {e}"));
        let dt = t0.elapsed().as_secs_f64();
        let arg = model::hostmath::argmax_row(&logits) as usize;
        agree += usize::from(Some(arg) == want);
        let n = tokens.len() as f64;
        let (req, io) = (model.w.bytes_requested() - req0, proc_io("read_bytes") - io0);
        let st = model.expert_cache_stats();
        if phase != "prefill" {
            (decode_t, decode_n, decode_io, decode_req) = (decode_t + dt, decode_n + 1, decode_io + io, decode_req + req);
        }
        rows.push(format!(
            "{phase}: {dt:.2} s ({:.2} s/token), checkpoint {:.2} GB/token decoded, asked {:.2} GB/token, storage {:.2} GB/token read, rchar {:.2} GB/token, experts {} hit {} read, token {arg} (reference {})",
            dt / n,
            (model.w.bytes_read() - b0) as f64 / 1e9 / n,
            req as f64 / 1e9 / n,
            io as f64 / 1e9 / n,
            (proc_io("rchar") - rc0) as f64 / 1e9 / n,
            st.hits,
            st.misses,
            want.map_or("-".to_string(), |w| w.to_string())
        ));
        if i + 1 == steps.len() && i + 1 < phases.len() + extra {
            steps.push((format!("greedy.{}", i + 1 - phases.len()), vec![arg as u32], None));
        }
        i += 1;
    }
    let st = model.expert_cache_stats();
    let peak = g.memory_usage().map_or(0, |u| u.peak_live);
    println!("timing, {label} ({:?} reads, quant, no taps; {plan_text}): greedy tokens {agree} of {} as the reference", model.w.reads(), phases.len());
    for row in &rows {
        println!("  {label} {row}");
    }
    println!(
        "  {label}: decode mean {:.2} s/token over {decode_n} steps, asked {:.2} GB/token, storage {:.2} GB/token; layer weights kept {:.1} GiB, expert cache {} experts {:.1} GiB ({} evictions in the last step); host peak RSS {:.1} GiB (decoded weights kept {:.1} GiB); device peak live {:.2} GiB",
        decode_t / decode_n.max(1) as f64,
        decode_req as f64 / 1e9 / decode_n.max(1) as f64,
        decode_io as f64 / 1e9 / decode_n.max(1) as f64,
        gib(model.resident_bytes()),
        st.entries,
        gib(st.bytes),
        st.evictions,
        gib(brain_testutil::peak_rss_bytes()),
        gib(model.w.kept_bytes()),
        gib(peak)
    );
    peak
}

#[brain_testutil::test]
fn the_first_layers_of_the_release_reproduce_the_reference_on_real_weights() {
    let Some(r) = release() else { return };
    let Some((dir, layers)) = goldens(&r, "golden/deepseek41-real") else { return };
    let g = gpu_core::testgpu::dev(kernels());
    parity(&r, &g, &dir, layers, false, None);
}

#[brain_testutil::test]
fn the_whole_release_reproduces_the_reference_logits_on_one_device() {
    let Some(r) = release() else { return };
    let Some((dir, layers)) = goldens(&r, "golden/deepseek41-full") else { return };
    assert_eq!(layers, r.cfg.n_layers as usize, "golden/deepseek41-full must cover every layer");
    let g = gpu_core::testgpu::dev(kernels());
    let path = dir.join("quant/text.safetensors");
    if path.is_file() {
        let taps = brain_testutil::parity::load(&path);
        let phases = phases(&taps);
        let want: Vec<usize> = phases.iter().map(|(p, _)| taps[&format!("{p}/output_ids")].data[0] as usize).collect();
        drop(taps);
        let reserve = timing(&r, &g, layers, &phases, &want, Reads::Direct, Plan::Streamed, 0, "streamed");
        let host_reserve = brain_testutil::peak_rss_bytes();
        // buffered reads: the scenario only (on a file system that reads ahead regardless of the advice, each step
        // reads tens of times the bytes it uses); the Engram tables in host memory in the first planned run only (each
        // run opens the checkpoint afresh, and the tables are read whole)
        for (reads, eviction, steps, label, host) in [
            (Reads::Direct, ExpertEviction::Lru, GREEDY_STEPS, "cached-lru", Some(host_reserve)),
            (Reads::Direct, ExpertEviction::Lfu, GREEDY_STEPS, "cached-lfu", None),
            (Reads::Buffered, ExpertEviction::Lru, 0, "cached-lru-buffered", None),
        ] {
            timing(&r, &g, layers, &phases, &want, reads, Plan::Planned { reserve, eviction, host_reserve: host }, steps, label);
        }
    }
    parity(&r, &g, &dir, layers, true, None);
}


/// Per-kernel device time over `steps` steps since `g`'s kernel timers were reset (`Gpu::kernel_times`), printed per
/// step, most expensive first, with their sum: the device-side breakdown where a CUDA trace is not available.
pub(crate) fn print_kernel_times(g: &Gpu, label: &str, steps: usize) {
    let Some(mut times) = g.kernel_times() else {
        println!("{label}: kernel timing not available on this backend");
        return;
    };
    times.sort_by(|a, b| b.1.total_cmp(&a.1));
    let n = steps.max(1) as f64;
    let total: f64 = times.iter().map(|t| t.1).sum();
    let launches: u64 = times.iter().map(|t| t.2).sum();
    // the backend reports milliseconds
    println!("{label}: device time {:.2} ms per step over {} launches per step", total / n, launches as f64 / n);
    for (name, t, count) in times.iter().take(16) {
        println!("{label}:   {name:<48} {:8.3} ms {:8.0} launches", t / n, *count as f64 / n);
    }
}

/// Greedy decode steps [`the_cached_decode_step_under_a_profiler`] runs before the profiled ones, so the expert cache
/// holds most of what a step selects (as in the planned timing run's later steps).
const PROFILE_WARM_STEPS: usize = 8;
/// Decode steps run inside the `ds41.profile` range, each in a `ds41.decode` range.
const PROFILE_STEPS: usize = 3;

/// A profiling harness, not a gate: the whole model with the device's free memory planned as the timing run plans it
/// (the streamed prefill's peak is the reserve), quant numerics, no taps; after the prefill and
/// [`PROFILE_WARM_STEPS`] greedy decode steps, [`PROFILE_STEPS`] more inside an NVTX range `ds41.profile`, so Nsight
/// Systems captures only those (`nsys profile --capture-range=nvtx --nvtx-capture=ds41.profile`); the forward's own
/// ranges (`ds41.layer`, `ds41.weights`, `ds41.attention`, `ds41.router_readback`, `ds41.experts`,
/// `ds41.shared_expert`, `ds41.head`) split each step.
#[brain_testutil::test]
#[ignore = "a profiling harness for one GPU with the release and its goldens; run it under Nsight Systems"]
fn the_cached_decode_step_under_a_profiler() {
    let Some(r) = release() else { return };
    let Some((dir, layers)) = goldens(&r, "golden/deepseek41-full") else { return };
    let path = dir.join("quant/text.safetensors");
    if !path.is_file() {
        brain_testutil::skip(&format!("{}: absent (run {DUMPER})", path.display()));
        return;
    }
    let taps = brain_testutil::parity::load(&path);
    let prompt = phases(&taps).swap_remove(0).1;
    drop(taps);
    let g = gpu_core::testgpu::dev(kernels());
    // Nsight Systems 2023.4's CUDA trace faults inside a newer toolkit's vendor library: the profiled run's products
    // decline it (the decode steps it profiles take none; a prefill's many-row products take the in-house kernels)
    g.set_declines_library(true);
    g.reset_memory_peak();
    let w = Weights::open_with(&r.ckpt, &r.cfg, Reads::Direct).unwrap_or_else(|e| panic!("{e}"));
    let model = Model::new(&g, r.cfg.clone(), w, r.vocab.clone(), Numerics::Quant, layers).unwrap_or_else(|e| panic!("{e}"));
    let mut cache = model.cache(prompt.len() + PROFILE_WARM_STEPS + 2 * PROFILE_STEPS);
    let t0 = Instant::now();
    let mut logits = model.forward(&mut cache, &prompt, None).unwrap_or_else(|e| panic!("prefill: {e}"));
    let prefill = t0.elapsed().as_secs_f64();
    // the streamed prefill's peak is the working set the plan reserves
    let reserve = g.memory_usage().map_or(0, |u| u.peak_live);
    let Some(avail) = device_available(&g) else {
        brain_testutil::skip("the device's free memory is not measurable here, so there is nothing to plan with");
        return;
    };
    let room = avail.saturating_sub(reserve);
    let dense = model.dense_resident_bytes().min(room);
    model.set_resident_budget(dense);
    model.set_expert_cache(room - dense, ExpertEviction::Lru);
    println!(
        "profile: prefill {prefill:.2} s ({:.2} s/token, streamed); reserve {:.1} GiB, layer weights {:.1} GiB, expert cache {:.1} GiB",
        prefill / prompt.len() as f64,
        gib(reserve),
        gib(dense),
        gib(room - dense)
    );
    let mut _profile = None;
    for i in 0..PROFILE_WARM_STEPS + PROFILE_STEPS {
        let profiled = i >= PROFILE_WARM_STEPS;
        if i == PROFILE_WARM_STEPS {
            _profile = Some(gpu_core::markers::range(c"ds41.profile"));
        }
        let _step = profiled.then(|| gpu_core::markers::range(c"ds41.decode"));
        let token = model::hostmath::argmax_row(&logits) as u32;
        model.reset_expert_cache_stats();
        let (req0, t1) = (model.w.bytes_requested(), Instant::now());
        logits = model.forward(&mut cache, &[token], None).unwrap_or_else(|e| panic!("decode {i}: {e}"));
        let st = model.expert_cache_stats();
        println!(
            "profile: {} step {i}: {:.3} s, asked {:.2} GB, experts {} hit {} read",
            if profiled { "profiled" } else { "warm" },
            t1.elapsed().as_secs_f64(),
            (model.w.bytes_requested() - req0) as f64 / 1e9,
            st.hits,
            st.misses
        );
    }
    drop(_profile);
    // the same steps' device time per kernel, timed by the backend (slower steps: each launch is timed)
    if g.set_kernel_timing(true) {
        g.reset_kernel_times();
        for _ in 0..PROFILE_STEPS {
            let token = model::hostmath::argmax_row(&logits) as u32;
            logits = model.forward(&mut cache, &[token], None).unwrap_or_else(|e| panic!("timed decode: {e}"));
        }
        print_kernel_times(&g, "profile kernels", PROFILE_STEPS);
        g.set_kernel_timing(false);
    }
}

/// Batch sizes the throughput harnesses run, as far as the card's memory and the time limit allow.
pub(crate) const BATCHES: [usize; 4] = [1, 8, 32, 128];
/// Decode steps each batch size is timed over (after its prefill).
pub(crate) const BATCH_STEPS: usize = 4;

/// `b` prompts of `len` tokens: the scenario's prompt, then token ids drawn at random (text tokens only),
/// so each sequence routes its own way, as a served batch does.
pub(crate) fn batch_prompts(cfg: &Deepseek41Config, first: &[u32], b: usize, len: usize) -> Vec<Vec<u32>> {
    let mut rng = data::rng::Lcg::random();
    let image = cfg.raw.image_token_id;
    (0..b)
        .map(|i| {
            if i == 0 {
                return first[..len.min(first.len())].to_vec();
            }
            (0..len)
                .map(|_| loop {
                    let t = rng.next_u32() % cfg.vocab;
                    if t != image {
                        break t;
                    }
                })
                .collect()
        })
        .collect()
}

/// One batch size's throughput: `prompts` prefilled in one `forward_batch` call, then `steps` greedy decode steps of
/// every sequence, one call each. Returns a report line and `(prefill tokens/s, decode tokens/s)`.
pub(crate) fn batched_run(model: &Model, prompts: &[Vec<u32>], steps: usize, label: &str) -> (String, f64, f64) {
    let b = prompts.len();
    let capacity = prompts.iter().map(Vec::len).max().unwrap_or(0) + steps + 1;
    let mut caches: Vec<_> = (0..b).map(|_| model.cache(capacity)).collect();
    model.reset_expert_cache_stats();
    let t0 = Instant::now();
    let logits = {
        let mut seqs: Vec<BatchSeq> = caches.iter_mut().zip(prompts).map(|(cache, tokens)| BatchSeq { cache, tokens }).collect();
        model.forward_batch(&mut seqs, None).unwrap_or_else(|e| panic!("{label} batch {b} prefill: {e}"))
    };
    let prefill = t0.elapsed().as_secs_f64();
    let pst = model.expert_cache_stats();
    let mut next: Vec<[u32; 1]> = logits.iter().map(|l| [model::hostmath::argmax_row(l) as u32]).collect();
    model.reset_expert_cache_stats();
    let mut per_step = Vec::new();
    let t1 = Instant::now();
    for _ in 0..steps {
        let t = Instant::now();
        let logits = {
            let mut seqs: Vec<BatchSeq> = caches.iter_mut().zip(&next).map(|(cache, tok)| BatchSeq { cache, tokens: &tok[..] }).collect();
            model.forward_batch(&mut seqs, None).unwrap_or_else(|e| panic!("{label} batch {b} decode: {e}"))
        };
        per_step.push(t.elapsed().as_secs_f64());
        next = logits.iter().map(|l| [model::hostmath::argmax_row(l) as u32]).collect();
    }
    let decode = t1.elapsed().as_secs_f64();
    let dst = model.expert_cache_stats();
    let rows: usize = prompts.iter().map(Vec::len).sum();
    let (ptps, dtps) = (rows as f64 / prefill, (b * steps) as f64 / decode.max(1e-9));
    let line = format!(
        "{label} batch {b}: prefill {rows} tokens in {prefill:.2} s ({ptps:.1} tokens/s, experts {} hit {} read); decode {steps} steps {:.3} s/step ({dtps:.2} tokens/s; steps {:?} s; experts {} hit {} read)",
        pst.hits,
        pst.misses,
        decode / steps.max(1) as f64,
        per_step.iter().map(|t| (t * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
        dst.hits,
        dst.misses
    );
    (line, ptps, dtps)
}

/// The batched forward's throughput on one device, quant numerics, no taps, at each of [`BATCHES`] (as far as the
/// device's memory holds the batch's working set): a first prefill of the largest batch with nothing cached measures
/// the working set; the device's free memory less that keeps the dense layers and caches experts (LRU); the Engram
/// tables go to host memory as far as the host's measured free memory holds them; then per batch size one batched
/// prefill and [`BATCH_STEPS`] batched greedy decode steps are timed. Every batch size runs on the same model, so the
/// expert cache carries over from the one before.
#[brain_testutil::test]
#[ignore = "a throughput harness for one GPU with the release; long (storage-bound past a few sequences)"]
fn the_batched_decode_throughput_on_one_device() {
    let Some(r) = release() else { return };
    let Some((dir, layers)) = goldens(&r, "golden/deepseek41-full") else { return };
    let path = dir.join("quant/text.safetensors");
    if !path.is_file() {
        brain_testutil::skip(&format!("{}: absent (run {DUMPER})", path.display()));
        return;
    }
    let taps = brain_testutil::parity::load(&path);
    let prompt = phases(&taps).swap_remove(0).1;
    drop(taps);
    let g = gpu_core::testgpu::dev(kernels());
    let w = Weights::open_with(&r.ckpt, &r.cfg, Reads::Direct).unwrap_or_else(|e| panic!("{e}"));
    let model = Model::new(&g, r.cfg.clone(), w, r.vocab.clone(), Numerics::Quant, layers).unwrap_or_else(|e| panic!("{e}"));
    let largest = *BATCHES.last().expect("batch sizes");
    g.reset_memory_peak();
    let live0 = g.memory_usage().map_or(0, |u| u.live);
    let t0 = Instant::now();
    let (first, ..) = batched_run(&model, &batch_prompts(&r.cfg, &prompt, largest, prompt.len()), 0, "streamed");
    let reserve = g.memory_usage().map_or(0, |u| u.peak_live.saturating_sub(live0));
    println!("batched: {first} (first call, nothing cached, {:.1} s); working set {:.2} GiB", t0.elapsed().as_secs_f64(), gib(reserve));
    let Some(avail) = device_available(&g) else {
        brain_testutil::skip("the device's free memory is not measurable here, so there is nothing to plan with");
        return;
    };
    let room = avail.saturating_sub(reserve);
    let dense = model.dense_resident_bytes().min(room);
    model.set_resident_budget(dense);
    model.set_expert_cache(room - dense, ExpertEviction::Lru);
    let host = host_available().unwrap_or(0);
    let (tables, held) = model.hold_engram_tables(host.saturating_sub(brain_testutil::peak_rss_bytes())).unwrap_or_else(|e| panic!("{e}"));
    println!(
        "batched: device available {:.1} GiB, reserve {:.1} GiB: layer weights {:.1} GiB, expert cache {:.1} GiB ({} experts); host available {:.1} GiB, Engram tables held {tables} ({:.1} GiB)",
        gib(avail),
        gib(reserve),
        gib(dense),
        gib(room - dense),
        (room - dense) / model.expert_bytes().max(1),
        gib(host),
        gib(held)
    );
    for b in BATCHES {
        let (line, ..) = batched_run(&model, &batch_prompts(&r.cfg, &prompt, b, prompt.len()), BATCH_STEPS, "one device");
        println!("batched: {line}");
    }
    println!("batched: device peak live {:.1} GiB, host peak RSS {:.1} GiB", gib(g.memory_usage().map_or(0, |u| u.peak_live)), gib(brain_testutil::peak_rss_bytes()));
}
