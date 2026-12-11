// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for fine-tuning new model architectures on accelerators with every device
// gradient held to a host reference for its clients. If your team needs expertise in GPU training of hybrid sparse
// decoders then you can procure our services by sending an email to info@swedishembedded.com.

//! `qwen4exp::train::device` against the host trainer (`qwen4exp::train`, itself f64-gradchecked) on the tiny reference
//! checkpoint, and its new backward kernels against f64 finite differences:
//!
//! - the gated residual read/write and per-stream RMSNorm backward kernels equal the derivatives of their forwards;
//! - one LoRA step over every site (the routed experts' too, which then run expert by expert through the trainer's
//!   linears): the loss and every adapter factor's gradient equal the host's (the host's effective-weight gradient
//!   projected onto the factors), the host's routes replayed;
//! - one full fine-tune step: the loss and every trained tensor's gradient equal the host's, and the loss after one
//!   AdamW step equals the host's after its own;
//! - recomputing each layer in the backward gives keeping's loss and gradients bit for bit;
//! - a full fine-tune drives a fixed batch's loss to near zero;
//! - a full fine-tune streamed through a one-layer window (the shared layer-streaming trainer) trains exactly what the
//!   build holding every layer trains, and what the plain device optimizer trains to rounding, holding fewer bytes.
//!
//! QSA's sparse attention is workgroup-barrier kernels (`model::lsa::native`), so the trainer runs on a GPU (`--
//! --device gpuN --backend cuda`) or the software Vulkan adapter; the CPU JIT skips the trainer tests.

use std::collections::{BTreeSet, HashMap};

use data::rng::Lcg;
use gpu_core::Gpu;
use model::lora::HostLoraCfg;
use model::saved::{BlockStep, SavedPolicy};
use qwen4exp::train::device::{self, BaseResidency, DeviceTrainer};
use qwen4exp::train::{Adapter, Example, FullConfig, FullTrainer, LoraTargets, Net};

use super::train::{overfit, report, sequence, tiny};

/// Relative L2 bound on a device gradient against the host's: the chunked delta rule, the native sparse attention's
/// online softmax and the device GEMMs reassociate f32 sums the host evaluates token by token.
const GRAD_TOL: f64 = 2e-4;
/// Relative bound on the loss against the host's.
const LOSS_TOL: f64 = 1e-5;

fn pipes() -> &'static [(&'static str, &'static str)] {
    static PIPES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    PIPES.get_or_init(device::pipelines)
}

/// The test device, `None` (skipped) where QSA's barrier kernels do not run.
fn device() -> Option<Gpu> {
    let g = gpu_core::testgpu::dev(pipes());
    if !g.caps().workgroup_reductions {
        brain_testutil::skip_unavailable("the device trainer's sparse attention runs workgroup-barrier kernels, which this backend does not");
        return None;
    }
    Some(g)
}

fn batch(seed: u64, sequences: usize, tokens: usize) -> Vec<Example> {
    let mut rng = Lcg::new(seed);
    (0..sequences).map(|_| Example::new(sequence(&mut rng, tokens, 512))).collect()
}

/// `sum_i a_i b_i` over the `[rows, inner]` and `[inner, cols]` row-major matrices, transposed as asked, in f64.
fn matmul(a: &[f32], b: &[f32], (rows, inner, cols): (usize, usize, usize), ta: bool, tb: bool) -> Vec<f64> {
    let at = |r: usize, i: usize| f64::from(if ta { a[i * rows + r] } else { a[r * inner + i] });
    let bt = |i: usize, c: usize| f64::from(if tb { b[c * inner + i] } else { b[i * cols + c] });
    (0..rows * cols).map(|o| (0..inner).map(|i| at(o / cols, i) * bt(i, o % cols)).sum()).collect()
}

fn rel_l2_64(got: &[f32], want: &[f64]) -> f64 {
    let (d, w) = got.iter().zip(want).fold((0f64, 0f64), |(d, w), (&a, &b)| (d + (f64::from(a) - b).powi(2), w + b.powi(2)));
    (d / w.max(1e-300)).sqrt()
}

// ---- kernels ----------------------------------------------------------------------------------------------------

const KERNELS: &[(&str, &str)] = &[
    ("rmsnorm_streams", kernels::RMSNORM_STREAMS),
    ("rmsnorm_streams_bwd", kernels::RMSNORM_STREAMS_BWD),
    ("gated_residual_read", kernels::GATED_RESIDUAL_READ),
    ("gated_residual_read_bwd", kernels::GATED_RESIDUAL_READ_BWD),
    ("gated_residual_write", kernels::GATED_RESIDUAL_WRITE),
    ("gated_residual_write_bwd", kernels::GATED_RESIDUAL_WRITE_BWD),
];

fn fill(rng: &mut Lcg, n: usize, scale: f64) -> Vec<f32> {
    (0..n).map(|_| rng.scaled(scale as f32)).collect()
}

/// Central differences of `loss` in f64 at `x` along each coordinate.
fn numeric(x: &[f32], loss: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let base: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    (0..x.len())
        .map(|i| {
            let h = 1e-6;
            let (mut a, mut b) = (base.clone(), base.clone());
            a[i] += h;
            b[i] -= h;
            (loss(&a) - loss(&b)) / (2.0 * h)
        })
        .collect()
}

#[brain_testutil::test]
fn the_gated_residual_backward_kernels_match_finite_differences() {
    let g = gpu_core::testgpu::dev(KERNELS);
    let slot = |n: &str| g.kernel_index(n).unwrap();
    let (rows, hc, d) = (3usize, 4usize, 70usize);
    let width = hc * d;
    let mut rng = Lcg::new(21);
    let eps = 1e-6f64;

    // rmsnorm_streams: L = sum dy * w * x / rms(x per stream).
    let (x, w, dy) = (fill(&mut rng, rows * width, 1.5), fill(&mut rng, width, 1.0), fill(&mut rng, rows * width, 1.0));
    let rms_loss = |x: &[f64], w: &[f64]| -> f64 {
        let mut l = 0.0;
        for seg in 0..rows * hc {
            let xs = &x[seg * d..(seg + 1) * d];
            let inv = 1.0 / (xs.iter().map(|v| v * v).sum::<f64>() / d as f64 + eps).sqrt();
            for c in 0..d {
                l += f64::from(dy[seg * d + c]) * w[(seg % hc) * d + c] * xs[c] * inv;
            }
        }
        l
    };
    let w64: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
    let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let want_dx = numeric(&x, |x| rms_loss(x, &w64));
    let want_dw = numeric(&w, |w| rms_loss(&x64, w));
    let (xb, wb, dyb) = (g.storage_init("x", &x), g.storage_init("w", &w), g.storage_init("dy", &dy));
    let (dx, dwrow) = (g.storage((rows * width) as u64), g.storage((rows * width) as u64));
    let p = [d as u32, hc as u32, rows as u32, gpu_core::f(eps as f32)];
    g.submit(&[], &[g.dispatch(slot("rmsnorm_streams_bwd"), &[&xb, &wb, &dyb, &dx, &dwrow], &p, gpu_core::Dispatch::Workgroups((rows * hc) as u32))]);
    let (got_dx, rowsum) = (g.read(&dx, rows * width), g.read(&dwrow, rows * width));
    let got_dw: Vec<f32> = (0..width).map(|c| (0..rows).map(|r| rowsum[r * width + c]).sum()).collect();
    let (e_dx, e_dw) = (rel_l2_64(&got_dx, &want_dx), rel_l2_64(&got_dw, &want_dw));

    // gated_residual_read: L = sum dr * mean_g sigmoid(u) n.
    let (n, u, dr) = (fill(&mut rng, rows * width, 1.0), fill(&mut rng, rows * width, 2.0), fill(&mut rng, rows * d, 1.0));
    let read_loss = |n: &[f64], u: &[f64]| -> f64 {
        (0..rows * d).map(|i| (0..hc).map(|gi| (i / d) * width + gi * d + i % d).map(|o| n[o] / (1.0 + (-u[o]).exp())).sum::<f64>() / hc as f64 * f64::from(dr[i])).sum()
    };
    let (n64, u64_): (Vec<f64>, Vec<f64>) = (n.iter().map(|&v| f64::from(v)).collect(), u.iter().map(|&v| f64::from(v)).collect());
    let want_dn = numeric(&n, |n| read_loss(n, &u64_));
    let want_du = numeric(&u, |u| read_loss(&n64, u));
    let (nb, ub, drb) = (g.storage_init("n", &n), g.storage_init("u", &u), g.storage_init("dr", &dr));
    let (dn, du) = (g.storage((rows * width) as u64), g.storage((rows * width) as u64));
    g.submit(&[], &[g.step(slot("gated_residual_read_bwd"), &[&drb, &nb, &ub, &dn, &du], &[rows as u32, hc as u32, d as u32], (rows * width) as u32)]);
    let (e_dn, e_du) = (rel_l2_64(&g.read(&dn, rows * width), &want_dn), rel_l2_64(&g.read(&du, rows * width), &want_du));

    // gated_residual_write: L = sum dy * (x + 2 sigmoid(q) b).
    let (b, q, dyw) = (fill(&mut rng, rows * d, 1.0), fill(&mut rng, rows * hc, 2.0), fill(&mut rng, rows * width, 1.0));
    let write_loss = |b: &[f64], q: &[f64]| -> f64 {
        (0..rows * width).map(|i| f64::from(dyw[i]) * 2.0 / (1.0 + (-q[(i / width) * hc + (i % width) / d]).exp()) * b[(i / width) * d + i % d]).sum()
    };
    let (b64, q64): (Vec<f64>, Vec<f64>) = (b.iter().map(|&v| f64::from(v)).collect(), q.iter().map(|&v| f64::from(v)).collect());
    let want_db = numeric(&b, |b| write_loss(b, &q64));
    let want_dq = numeric(&q, |q| write_loss(&b64, q));
    let (bb, qb, dywb) = (g.storage_init("b", &b), g.storage_init("q", &q), g.storage_init("dyw", &dyw));
    let (db, dq) = (g.storage((rows * d) as u64), g.storage((rows * hc) as u64));
    g.submit(&[], &[g.step(slot("gated_residual_write_bwd"), &[&dywb, &bb, &qb, &db, &dq], &[rows as u32, hc as u32, d as u32], (rows * d + rows * hc) as u32)]);
    let (e_db, e_dq) = (rel_l2_64(&g.read(&db, rows * d), &want_db), rel_l2_64(&g.read(&dq, rows * hc), &want_dq));

    println!("backward kernels vs f64 differences: rmsnorm_streams dx {e_dx:.2e} dw {e_dw:.2e}; read dn {e_dn:.2e} du {e_du:.2e}; write db {e_db:.2e} dq {e_dq:.2e}");
    for (what, e) in [("rmsnorm_streams dx", e_dx), ("rmsnorm_streams dw", e_dw), ("read dn", e_dn), ("read du", e_du), ("write db", e_db), ("write dq", e_dq)] {
        assert!(e < 1e-5, "{what}: rel L2 {e:.3e} against f64 finite differences");
    }
}

// ---- the trainer against the host -------------------------------------------------------------------------------

/// A LoRA over every site, the routed experts and the head included, with nonzero `B` (a fresh adapter's `B = 0`
/// makes every `dA` zero).
fn nonzero_adapter(text: &qwen4exp::config::TextConfig, cfg: HostLoraCfg) -> Adapter {
    let fresh = Adapter::new(text, LoraTargets { experts: true, head: true }, cfg);
    let mut rng = Lcg::new(31);
    let tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = fresh
        .to_tensors()
        .into_iter()
        .map(|(n, s, mut v)| {
            if v.iter().all(|&x| x == 0.0) {
                v.iter_mut().for_each(|x| *x = rng.scaled(0.05));
            }
            (n, (s, v))
        })
        .collect();
    Adapter::from_tensors(text, LoraTargets { experts: true, head: true }, cfg, &tensors).unwrap()
}

/// The worst relative L2 of the device's factor gradients against the host's effective-weight gradients `host`
/// projected onto the factors (`dA = s Bᵀ dW`, `dB = s dW Aᵀ`), its name and how many were compared.
fn factor_errors(adapter: &Adapter, cfg: HostLoraCfg, host: &qwen4exp::train::Params<f32>, dt: &DeviceTrainer) -> (f64, String, usize) {
    let tensors = adapter.to_tensors();
    let factors: HashMap<&str, (&Vec<usize>, &Vec<f32>)> = tensors.iter().map(|(n, s, v)| (n.as_str(), (s, v))).collect();
    let (mut worst, mut worst_name, mut checked) = (0f64, String::new(), 0);
    for site in adapter.site_names() {
        let stem = site.strip_suffix(".weight").unwrap();
        let (a_name, b_name) = model::adapter::device::lora_names(stem);
        let ((sa, a), (sb, b)) = (factors[a_name.as_str()], factors[b_name.as_str()]);
        let (rank, inn, out) = (sa[0], sa[1], sb[0]);
        let dw = host.get(&site).unwrap();
        let s = f64::from(cfg.scale());
        let want_a: Vec<f64> = matmul(b, dw, (rank, out, inn), true, false).iter().map(|v| v * s).collect();
        let want_b: Vec<f64> = matmul(dw, a, (out, inn, rank), false, true).iter().map(|v| v * s).collect();
        for (name, want) in [(&a_name, want_a), (&b_name, want_b)] {
            let e = rel_l2_64(&dt.read_grad(name).unwrap(), &want);
            if e > worst {
                (worst, worst_name) = (e, name.clone());
            }
            checked += 1;
        }
    }
    (worst, worst_name, checked)
}

#[brain_testutil::test]
fn a_device_lora_step_matches_the_host() {
    let Some(t) = tiny() else { return };
    let Some(gpu) = device() else { return };
    let cfg = HostLoraCfg { rank: 4, alpha: 8.0, seed: 7 };
    let adapter = nonzero_adapter(&t.cfg.text, cfg);
    let examples = batch(41, 2, 24);
    let effective = adapter.effective(&t.params).unwrap();
    let host = Net::new(&t.cfg.text, &t.params, Some(&effective), &t.table).step(&examples, &adapter.site_names(), None, SavedPolicy::Keep).unwrap();

    let tensors = adapter.to_tensors();
    let mut dt = DeviceTrainer::lora(gpu, &t.cfg, &t.params, &t.table, &tensors, cfg.scale(), 1e-3).unwrap();
    let got = dt.gradients(&examples, Some(&host.routes)).unwrap();
    let loss_err = (got.loss - host.loss).abs() / host.loss;
    let (worst, worst_name, checked) = factor_errors(&adapter, cfg, &host.grads, &dt);
    println!("device LoRA step vs host ({}): loss {:.6} vs {:.6} (rel {loss_err:.2e}); {checked} factor gradients, worst rel L2 {worst:.2e} ({worst_name})", gpu_core::backend_name(), got.loss, host.loss);
    assert!(loss_err < LOSS_TOL, "loss {} vs host {}", got.loss, host.loss);
    assert!(worst < GRAD_TOL, "{worst_name}: rel L2 {worst:.3e} against the host's projected gradient");
}

#[brain_testutil::test]
fn a_device_full_fine_tune_step_matches_the_host() {
    let Some(t) = tiny() else { return };
    let Some(gpu) = device() else { return };
    let examples = batch(43, 2, 24);
    let cfg = FullConfig::new(2e-3);
    let trainable = qwen4exp::train::full_trainable(&t.cfg, cfg.targets).unwrap();
    let host = Net::new(&t.cfg.text, &t.params, None, &t.table).step(&examples, &trainable, None, SavedPolicy::Keep).unwrap();

    let mut dt = DeviceTrainer::full(gpu, &t.cfg, &t.params, &t.table, cfg).unwrap();
    assert_eq!(dt.trainable(), &trainable, "the device trains what the host trains");
    let got = dt.gradients(&examples, Some(&host.routes)).unwrap();
    let loss_err = (got.loss - host.loss).abs() / host.loss;
    let (mut worst, mut worst_name) = (0f64, String::new());
    for (name, want) in host.grads.iter() {
        let want: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
        let e = rel_l2_64(&dt.read_grad(name).unwrap(), &want);
        if e > worst {
            (worst, worst_name) = (e, name.to_string());
        }
    }
    let mut host_ft = FullTrainer::new(&t.cfg, t.params.clone(), &t.table, cfg).unwrap();
    host_ft.step(&examples).unwrap();
    dt.step(&examples).unwrap();
    let (after_host, after_device) = (host_ft.loss(&examples).unwrap(), dt.loss(&examples).unwrap());
    let after_err = (after_device - after_host).abs() / after_host;
    println!(
        "device full fine-tune step vs host ({}): loss {:.6} vs {:.6} (rel {loss_err:.2e}); {} gradients, worst rel L2 {worst:.2e} ({worst_name}); after one AdamW step {after_device:.6} vs {after_host:.6} (rel {after_err:.2e})",
        gpu_core::backend_name(),
        got.loss,
        host.loss,
        trainable.len()
    );
    assert!(loss_err < LOSS_TOL, "loss {} vs host {}", got.loss, host.loss);
    assert!(worst < GRAD_TOL, "{worst_name}: rel L2 {worst:.3e} against the host's gradient");
    assert!(after_err < 1e-4, "after one step: device {after_device} vs host {after_host}");
}

#[brain_testutil::test]
fn recomputing_each_layer_gives_keepings_gradients_bit_for_bit() {
    let Some(t) = tiny() else { return };
    let Some(gpu) = device() else { return };
    let examples = batch(45, 2, 20);
    let names: BTreeSet<String> = qwen4exp::train::full_trainable(&t.cfg, Default::default()).unwrap();
    let step = |policy: SavedPolicy| -> Result<BlockStep, String> {
        let mut dt = DeviceTrainer::full(gpu.share(), &t.cfg, &t.params, &t.table, FullConfig::new(1e-3))?;
        dt.set_saved_policy(policy);
        let s = dt.gradients(&examples, None)?;
        let grads = names.iter().map(|n| Ok((n.clone(), dt.read_grad(n)?.into_iter().map(|v| u64::from(v.to_bits())).collect()))).collect::<Result<_, String>>()?;
        Ok(BlockStep { loss: s.loss.to_bits(), grads, held_caches: s.held_layers })
    };
    model::saved::check_block_recompute("qwen4exp device trainer", step).unwrap_or_else(|e| panic!("{e}"));
}

/// The bits of every trainable tensor's gradient and value, by name.
fn trained_bits(dt: &DeviceTrainer) -> Vec<(String, Vec<u32>, Vec<u32>)> {
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
    dt.trainable().iter().map(|n| (n.clone(), bits(dt.read_grad(n).unwrap()), bits(dt.read_weight(n).unwrap()))).collect()
}

/// A fresh trainer of one build.
type Builder = Box<dyn Fn() -> DeviceTrainer<'static>>;
/// A step's loss and the bits of every trained tensor's gradient and value ([`trained_bits`]), as bits.
type StepBits = (u64, Vec<(String, Vec<u32>, Vec<u32>)>);

/// Three clipped AdamW steps of a fresh trainer from `build` on `examples`: each step's loss and the bits of every
/// trained tensor's gradient and value before its update.
fn clipped_run(build: &dyn Fn() -> DeviceTrainer<'static>, examples: &[Example]) -> Vec<StepBits> {
    let mut dt = build();
    (1..=3u32)
        .map(|step| {
            let loss = dt.gradients(examples, None).unwrap().loss;
            let trained = trained_bits(&dt);
            dt.adamw_step(step, 1e-3, 0.0, Default::default(), Some(1e-6), 1.0).unwrap();
            (loss.to_bits(), trained)
        })
        .collect()
}

/// Two trainers built alike and stepped alike are one run: their losses, gradients and updated values agree bit for
/// bit over several clipped AdamW steps, so a run stopped and resumed can continue the one it was. A clip bound below
/// every step's gradient norm makes each update depend on the norm reduced over all the trained tensors.
#[brain_testutil::test]
fn two_device_trainers_built_alike_train_bit_for_bit_alike() {
    let Some(gpu) = device() else { return };
    let lora = HostLoraCfg { rank: 4, alpha: 8.0, seed: 7 };
    let dir = super::support::TempDir::new("device-train-alike");
    let kq = super::device::stored::kq_config();
    let path = dir.path().join("canonical.gguf");
    super::device::stored::CanonicalGguf::write(&path, &kq);
    let kq_adapter = nonzero_adapter(&kq.text, lora).to_tensors();
    let kq_examples: Vec<Example> = batch(57, 2, 20)
        .into_iter()
        .map(|mut e| {
            e.tokens.iter_mut().for_each(|t| *t %= kq.text.vocab_size as u32);
            e
        })
        .collect();
    let stored = |residency| {
        let (gpu, kq, adapter, path) = (gpu.share(), kq.clone(), kq_adapter.clone(), path.clone());
        Box::new(move || {
            let gguf = super::device::stored::CanonicalGguf::open(&path, &kq);
            DeviceTrainer::lora_stored(gpu.share(), &kq, gguf, &adapter, lora.scale(), 1e-3, residency).unwrap()
        }) as Builder
    };
    let mut cases: Vec<(&str, Builder, &[Example])> =
        vec![("LoRA over a GGUF in the release's encodings", stored(BaseResidency::Resident), &kq_examples), ("the same, streamed by layer", stored(BaseResidency::Streamed), &kq_examples)];
    let tiny_examples = batch(55, 2, 20);
    if let Some(t) = tiny() {
        // Held for the test's whole run: each case's builder borrows it as the trainer's base.
        let t: &'static super::train::Tiny = Box::leak(Box::new(t));
        let adapter = nonzero_adapter(&t.cfg.text, lora).to_tensors();
        let g = gpu.share();
        cases.push(("full fine-tune", Box::new(move || DeviceTrainer::full(g.share(), &t.cfg, &t.params, &t.table, FullConfig::new(1e-3)).unwrap()), &tiny_examples));
        let g = gpu.share();
        cases.push(("LoRA", Box::new(move || DeviceTrainer::lora(g.share(), &t.cfg, &t.params, &t.table, &adapter, lora.scale(), 1e-3).unwrap()), &tiny_examples));
    }
    for (what, build, examples) in &cases {
        let (first, second) = (clipped_run(build.as_ref(), examples), clipped_run(build.as_ref(), examples));
        for (step, (a, b)) in first.iter().zip(&second).enumerate() {
            assert_eq!(a.0, b.0, "{what}, step {}: loss {} vs {}", step + 1, f64::from_bits(a.0), f64::from_bits(b.0));
            for ((name, ga, wa), (_, gb, wb)) in a.1.iter().zip(&b.1) {
                assert!(wa == wb, "{what}, step {}: {name}'s value differs between two runs", step + 1);
                assert!(ga == gb, "{what}, step {}: {name}'s gradient differs between two runs", step + 1);
            }
        }
        println!("{what}: three clipped steps bit for bit alike in two runs ({})", gpu_core::backend_name());
    }
}

#[brain_testutil::test]
fn a_device_full_fine_tune_overfits_a_fixed_batch() {
    let Some(t) = tiny() else { return };
    let Some(gpu) = device() else { return };
    let examples = batch(47, 1, 16);
    let mut dt = DeviceTrainer::full(gpu, &t.cfg, &t.params, &t.table, FullConfig::new(4e-3)).unwrap();
    let losses = overfit(|| dt.step(&examples).unwrap(), 200);
    report("device full fine-tune, one sequence", &losses);
    assert!(*losses.last().unwrap() < super::train::OVERFIT, "loss {:.3e} after {} steps", losses.last().unwrap(), losses.len());
}

#[brain_testutil::test]
fn a_layer_streamed_full_fine_tune_trains_what_every_layer_held_trains() {
    let Some(t) = tiny() else { return };
    let private = gpu_core::testgpu::private(pipes());
    if !private.caps().workgroup_reductions {
        return brain_testutil::skip_unavailable("the device trainer's sparse attention runs workgroup-barrier kernels, which this backend does not");
    }
    let examples = batch(49, 1, 20);
    for clip in [None, Some(1e-3f32)] {
        let build = |precision: Option<&str>| {
            let cfg = FullConfig { clip, ..FullConfig::new(2e-3) };
            let mut dt = DeviceTrainer::full(private.new_like(pipes()), &t.cfg, &t.params, &t.table, cfg).unwrap();
            if let Some(p) = precision {
                dt.stream_layers(p).unwrap();
            }
            dt
        };
        let (mut plain, mut held, mut streamed) = (build(None), build(Some("weights=f32")), build(Some("weights=f32,window=1")));
        let (plain_bytes, streamed_bytes) = (plain.live_bytes(), streamed.live_bytes());
        for step in 1..=3 {
            let (reference, want, got) = (plain.step(&examples).unwrap(), held.step(&examples).unwrap(), streamed.step(&examples).unwrap());
            println!("clip {clip:?} step {step}: plain {reference:.7} every layer held {want:.7} streamed {got:.7}");
            assert_eq!(got.to_bits(), want.to_bits(), "clip {clip:?} step {step}: streamed loss {got}, every layer held {want}");
            assert!((got - reference).abs() <= 1e-5 * reference.abs(), "clip {clip:?} step {step}: streamed loss {got}, plain build {reference}");
        }
        for name in ["blocks.0.linear_attn.in_proj_qkv.weight", "blocks.3.self_attn.o_proj.weight", "blocks.5.mlp.experts.1.down.weight"] {
            let (a, b) = (held.read_weight(name).unwrap(), streamed.read_weight(name).unwrap());
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "clip {clip:?}: {name} differs streamed");
        }
        if let (Some(plain), Some(streamed)) = (plain_bytes, streamed_bytes) {
            println!("live device bytes: plain {plain}, streamed {streamed}");
            assert!(streamed < plain, "the streamed build holds {streamed} live bytes, the plain one {plain}");
        }
    }
}

/// LoRA over a base held as it is stored, against the host trainer over the same base decoded to f32: a GGUF file in
/// the official release's mix (Q4_K gate and up experts, Q8_0 down experts, Q8_0 and BF16 linears, F32 routers) and the
/// tiny checkpoint as a BF16 release. The device holds each frozen linear in its stored encoding, none in f32 beyond the
/// ones stored so; the loss and every factor's gradient (the routed experts' included) track the host's, exactly for
/// BF16 up to the reduction order and within the int8 activation quantization for the integer tiers.
#[brain_testutil::test]
fn lora_over_a_base_held_as_stored_tracks_the_host_over_its_decoded_values() {
    let Some(gpu) = device() else { return };
    let dir = super::support::TempDir::new("device-train-stored");
    let cfg = super::device::stored::kq_config();
    let path = dir.path().join("canonical.gguf");
    super::device::stored::CanonicalGguf::write(&path, &cfg);
    let gguf = super::device::stored::CanonicalGguf::open(&path, &cfg);
    let release = dir.path().join("release");
    let tiny = brain_testutil::testdata_path("golden/qwen4exp/tiny");
    let bf16 = brain_testutil::golden::Source::open(&tiny, "tools/goldens/qwen4exp_dump_reference.py").map(|_| {
        std::fs::create_dir_all(&release).unwrap();
        qwen4exp::train::export::encode_release(&tiny.join("checkpoint"), &release).unwrap_or_else(|e| panic!("{e}"));
        let tcfg = qwen4exp::Qwen4Config::from_json_checked(&std::fs::read_to_string(release.join("config.json")).unwrap()).unwrap();
        let source = qwen4exp::import::open_dir(&release, &tcfg, qwen4exp::import::ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
        (tcfg, source)
    });
    let lora = HostLoraCfg { rank: 4, alpha: 8.0, seed: 7 };
    // Measured on CUDA (P40): the GGUF's loss within rel 1.2e-4 and its factor gradients within rel L2 5.8e-2 (the int8
    // activations of its Q8_0 and K-quant products; the smallest projections move most), the BF16 release's within
    // 3e-8 and 1.7e-5.
    type Case = (&'static str, qwen4exp::Qwen4Config, Box<dyn qwen4exp::weights::Weights>, f64, f64);
    let mut cases: Vec<Case> = vec![("GGUF in the release's encodings", cfg, Box::new(gguf), 1e-3, 1e-1)];
    if let Some((tcfg, source)) = bf16 {
        cases.push(("BF16 release", tcfg, Box::new(source), LOSS_TOL, GRAD_TOL));
    }
    for (what, cfg, source, loss_tol, grad_tol) in cases {
        let params = qwen4exp::train::load(&cfg, source.as_ref()).unwrap();
        let adapter = nonzero_adapter(&cfg.text, lora);
        let examples = batch(53, 2, 20).into_iter().map(|mut e| {
            e.tokens.iter_mut().for_each(|t| *t %= cfg.text.vocab_size as u32);
            e
        });
        let examples: Vec<Example> = examples.collect();
        let effective = adapter.effective(&params).unwrap();
        let host = Net::new(&cfg.text, &params, Some(&effective), source.as_ref()).step(&examples, &adapter.site_names(), None, SavedPolicy::Keep).unwrap();
        let mut dt = DeviceTrainer::lora_stored(gpu.share(), &cfg, source.as_ref(), &adapter.to_tensors(), lora.scale(), 1e-3, BaseResidency::Resident).unwrap();
        let tiers = dt.stored_tiers();
        let got = dt.gradients(&examples, Some(&host.routes)).unwrap();
        let loss_err = (got.loss - host.loss).abs() / host.loss;
        let (worst, worst_name, checked) = factor_errors(&adapter, lora, &host.grads, &dt);
        println!("stored-base LoRA, {what} ({}): linears held {tiers:?}; loss {:.6} vs {:.6} (rel {loss_err:.2e}); {checked} factor gradients, worst rel L2 {worst:.2e} ({worst_name})", gpu_core::backend_name(), got.loss, host.loss);
        assert!(tiers.iter().all(|(dtype, _)| *dtype != gpu_core::select::Dtype::F32 || what.starts_with("GGUF")), "{what}: a stored linear widened to f32: {tiers:?}");
        assert!(loss_err < loss_tol, "{what}: loss {} vs host {}", got.loss, host.loss);
        assert!(worst < grad_tol, "{what}: {worst_name}: rel L2 {worst:.3e} against the host's projected gradient");

        // One layer of the base on the device at a time trains exactly what every layer held trains, in fewer bytes.
        // Each on a device of its own in turn, so the live bytes are the build's alone.
        let names: Vec<String> = dt.trainable().iter().cloned().collect();
        drop(dt);
        let run = |residency| {
            let own = gpu_core::testgpu::private(pipes());
            let mut t = DeviceTrainer::lora_stored(own.share(), &cfg, source.as_ref(), &adapter.to_tensors(), lora.scale(), 1e-3, residency).unwrap();
            let step = t.gradients(&examples, Some(&host.routes)).unwrap();
            let grads: Vec<Vec<u32>> = names.iter().map(|n| t.read_grad(n).unwrap().iter().map(|v| v.to_bits()).collect()).collect();
            (step.loss.to_bits(), grads, t.live_bytes())
        };
        let (streamed_loss, streamed_grads, streamed_bytes) = run(BaseResidency::Streamed);
        let (resident_loss, resident_grads, resident_bytes) = run(BaseResidency::Resident);
        assert_eq!(streamed_loss, resident_loss, "{what}: the streamed base's loss");
        for (name, (a, b)) in names.iter().zip(streamed_grads.iter().zip(&resident_grads)) {
            assert!(a == b, "{what}: {name}'s gradient differs with the base streamed");
        }
        println!("{what}: live device bytes with every layer held {resident_bytes:?}, one layer streamed {streamed_bytes:?}");
        if let (Some(r), Some(s)) = (resident_bytes, streamed_bytes) {
            assert!(s < r, "{what}: the streamed base holds {s} live bytes, the resident one {r}");
        }
    }
}
