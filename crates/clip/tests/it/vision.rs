// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `ClipVision` - the vanilla CLIP-L/14 image tower, its `PatchSource` bypass
//! seam, its non-native-grid position embedding, and its backward.
//!
//! ## What is actually gated here
//!
//! 1. **The seam is a seam.** `PatchSource::Pixels` and `PatchSource::Tokens`
//!    must produce **bit-identical** tower output when the tokens fed to the
//!    second are the ones the first's conv produced from the same pixels. Bit
//!    equality (not "close") is the whole point: it proves the two paths share
//!    one downstream graph rather than being two implementations that agree to
//!    5 decimals. The conv itself is independently re-computed on the host, so
//!    the test does not merely compare the tower to itself.
//! 2. **The learned position table is resampled, not assumed.** The tower runs
//!    at a grid the checkpoint was never trained at - that is CLIP's entire
//!    reason for existing inside DeepSeek-OCR - so the class-token row must
//!    survive untouched, the patch rows must go through the bicubic resample,
//!    and at the NATIVE grid the resample must be the identity bit for bit
//!    (otherwise every real-checkpoint forward silently drifts).
//! 3. **The backward is the adjoint of the forward.** Directional finite
//!    differences on both `PatchSource` paths and on both backends.
//! 4. **The training build's forward is the inference build's forward**, bit for
//!    bit - a gradient check compares a model against itself and cannot see a
//!    forward that drifted between the two builds.
//! 5. **The tiled GEMM is the naive one's values.** The tower registers
//!    `matmul_reg3`, which `model::vit::vit_block_fwd_cached` resolves by name
//!    for a block's four large linears once the output is at least one 128x128
//!    tile; every other test here runs the `tiny` fixture, which is far below
//!    that floor and therefore never dispatches it at all. One case runs a
//!    fixture ABOVE the floor against the same tower built without that kernel
//!    registered, and requires bit equality on both backends.
//!
//! No fixtures: the weights come from `clip::init`, so nothing here skips.

use std::collections::HashMap;
use std::sync::OnceLock;

use data::rng::Rng;
use gpu_core::Gpu;

use clip::config::{ClipVisionConfig, TextAct, VisionStem};
use clip::model::{ClipVision, PatchSource, CLIP_VISION_PIPELINES};

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

/// Deliberately pairwise-distinct dimensions, so a swapped extent cannot
/// cancel: `d_model 32`, `heads 4`, `head_dim 8`, `mlp 20`, `patch 2`,
/// native grid `5x5` (26 learned positions), 2 blocks.
///
/// The one arithmetic constraint the fixture must respect is the attention
/// backward's `d_ctx` binding, which has no offset Param, so each sample's
/// span is bound at `si*seq*D` and that must be 64-float aligned.
/// `26*32 = 832 = 13*64` (pixels path) and `22*32 = 704 = 11*64` (tokens path),
/// which is what lets the fixture run `B = 2` instead of a single sample.
fn tiny(act: TextAct) -> ClipVisionConfig {
    ClipVisionConfig {
        shape: gguf::deepseek_ocr_vision::ClipConfig {
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            ffn_hidden: 20,
            patch_size: 2,
            image_size: 10, // native grid 5x5
            n_positions: 26,
            layer_norm_eps: 1e-5,
        },
        act,
        stem: VisionStem::Clip,
    }
}

/// The NON-native grid the `Tokens` path runs at: `3x7`, so the position
/// resample DOWNsamples the height (5 -> 3) and UPsamples the width (5 -> 7) in
/// one call, and `gh != gw` catches a transposed grid.
const TOKEN_GRID: (u32, u32) = (3, 7);
const B: u32 = 2;

/// Which backend a case runs on. A *factory*, not a handle: `Gpu` is not
/// `Clone`, and several cases build two towers side by side. The default
/// backend's handles all come from the pooled test device
/// (`gpu_core::testgpu::dev`, keyed on the pipeline slice address), never a
/// fresh `Gpu::new` per model - that pattern deadlocks the driver under
/// `--test-threads`.
#[derive(Clone, Copy)]
enum Dev {
    Default,
    CpuJit,
}

impl Dev {
    fn gpu(self) -> Gpu {
        match self {
            Dev::Default => gpu_core::testgpu::dev(CLIP_VISION_PIPELINES),
            Dev::CpuJit => Gpu::new_cpu(CLIP_VISION_PIPELINES),
        }
    }
}

/// Both backends the workspace gates on: the GPU the binary's `--device` names
/// and the CPU Cranelift JIT. Without a `--device` naming a GPU the process runs
/// on the CPU, so `default` would be the CPU JIT a second time under the GPU's
/// contracts (bit-identity across `matmul` and `matmul_rows`, which are two
/// summation orders on the CPU): the matrix is the CPU alone then, and says so.
fn devices() -> Vec<(&'static str, Dev)> {
    let mut v: Vec<(&'static str, Dev)> = Vec::new();
    if brain_testutil::device::device().is_gpu() {
        v.push(("default", Dev::Default));
    } else {
        eprintln!("clip vision: the CPU half of the device matrix only; --device naming a GPU runs the other");
    }
    v.push(("cpu-jit", Dev::CpuJit));
    v
}

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.next_f32() - 0.5).collect()
}

// ---------------------------------------------------------------------------
// 1. the PatchSource seam
// ---------------------------------------------------------------------------

/// `Conv2d(3, D, k=patch, stride=patch, bias=False)` followed by NCHW -> NLC,
/// on the host. Written out longhand so the device path is compared against an
/// independent computation, not against itself.
fn host_patch_tokens(cfg: &ClipVisionConfig, b: u32, px: &[f32], w: &[f32]) -> Vec<f32> {
    let (d, p, s) = (cfg.d_model() as usize, cfg.patch() as usize, cfg.image_size() as usize);
    let g = cfg.native_grid() as usize;
    let mut out = vec![0f32; b as usize * g * g * d];
    for si in 0..b as usize {
        for gy in 0..g {
            for gx in 0..g {
                for c in 0..d {
                    let mut acc = 0f32;
                    for ci in 0..3 {
                        for kh in 0..p {
                            for kw in 0..p {
                                let px_i = ((si * 3 + ci) * s + gy * p + kh) * s + gx * p + kw;
                                let w_i = ((c * 3 + ci) * p + kh) * p + kw;
                                acc += px[px_i] * w[w_i];
                            }
                        }
                    }
                    out[((si * g + gy) * g + gx) * d + c] = acc;
                }
            }
        }
    }
    out
}

/// **The required test.** `encode(Pixels(px))` and
/// `encode(Tokens{ conv_patch_embed(px), grid })` are bit-identical.
#[brain_testutil::test]
fn pixels_and_tokens_paths_are_bit_identical() {
    let cfg = tiny(TextAct::QuickGelu);
    let init = clip::init::init_vision_weights(&cfg, 11);
    let px = clip::init::fixed_pixels(&cfg, B, 5);
    let native = (cfg.native_grid(), cfg.native_grid());

    for (label, dev) in devices() {
        let a = ClipVision::new_on(dev.gpu(), cfg.clone(), B, PatchSource::Pixels, &init);
        a.set_pixels(&px);
        a.forward();
        let tokens = a.read_tokens();
        let out_a = a.read_output();

        // The conv is real: recompute it on the host from the same weights.
        let host = host_patch_tokens(&cfg, B, &px, &init["patch_embed.weight"]);
        assert_eq!(host.len(), tokens.len(), "[{label}] token count");
        let worst = host.iter().zip(&tokens).map(|(h, t)| (h - t).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-5, "[{label}] device patch tokens differ from the host conv by {worst:e}");
        assert!(tokens.iter().any(|v| v.abs() > 1e-4), "[{label}] patch tokens are ~zero");

        // Same pixels, same weights, tokens injected through the bypass.
        let b_tower = ClipVision::new_on(dev.gpu(), cfg.clone(), B, PatchSource::Tokens { grid: native }, &init);
        b_tower.set_tokens(&tokens);
        b_tower.forward();
        let out_b = b_tower.read_output();

        assert_eq!(out_a.len(), out_b.len(), "[{label}] output length");
        assert!(out_a.iter().any(|v| v.abs() > 1e-4), "[{label}] tower output is ~zero");
        for (i, (x, y)) in out_a.iter().zip(&out_b).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "[{label}] out[{i}]: Pixels {x} vs Tokens {y} - the bypass is not the same graph"
            );
        }
    }
}

/// The seam refuses the two ways it could silently lie: uploading tokens into a
/// build whose conv would overwrite them, and uploading pixels into a build that
/// has no conv.
#[brain_testutil::test]
fn the_seam_refuses_the_wrong_input() {
    let cfg = tiny(TextAct::QuickGelu);
    let init = clip::init::init_vision_weights(&cfg, 3);
    let dev = Dev::CpuJit;

    let pixels = ClipVision::new_on(dev.gpu(), cfg.clone(), 1, PatchSource::Pixels, &init);
    let n = pixels.token_count();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pixels.set_tokens(&vec![0.0; n]))).is_err());

    let tokens = ClipVision::new_on(dev.gpu(), cfg.clone(), 1, PatchSource::Tokens { grid: TOKEN_GRID }, &init);
    let k = 3 * (cfg.image_size() * cfg.image_size()) as usize;
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tokens.set_pixels(&vec![0.0; k]))).is_err());
    assert_eq!(tokens.grid(), TOKEN_GRID);
    assert_eq!(tokens.seq_len(), 1 + TOKEN_GRID.0 * TOKEN_GRID.1);
}

// ---------------------------------------------------------------------------
// 2. the learned position embedding at a non-native grid
// ---------------------------------------------------------------------------

/// At the checkpoint's own grid the bicubic resample must be the IDENTITY, bit
/// for bit - `align_corners = 0` puts every output sample exactly on an input
/// sample, where the 4-tap cubic kernel collapses to weight 1 on one tap. If
/// this ever stops holding, every real-checkpoint forward drifts silently.
#[brain_testutil::test]
fn native_grid_pos_embed_is_the_table_bit_for_bit() {
    let cfg = tiny(TextAct::QuickGelu);
    let init = clip::init::init_vision_weights(&cfg, 17);
    for (label, dev) in devices() {
        let m = ClipVision::new_on(dev.gpu(), cfg.clone(), 1, PatchSource::Pixels, &init);
        m.forward();
        let got = m.read_pos_full();
        let want = &init["pos_embed"];
        assert_eq!(got.len(), want.len(), "[{label}] pos table length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "[{label}] pos_full[{i}]: {g} vs {w}");
        }
    }
}

/// At a grid the checkpoint was never trained at: the class-token row passes
/// through untouched, the patch rows are a real resample (they differ from any
/// table row), and a CONSTANT table resamples to that same constant - the
/// cheapest proof the four cubic weights sum to 1 in both axes.
#[brain_testutil::test]
fn non_native_grid_pos_embed_is_a_real_resample() {
    let cfg = tiny(TextAct::QuickGelu);
    let d = cfg.d_model() as usize;
    let seq = (1 + TOKEN_GRID.0 * TOKEN_GRID.1) as usize;
    let init = clip::init::init_vision_weights(&cfg, 19);

    for (label, dev) in devices() {
        let m = ClipVision::new_on(dev.gpu(), cfg.clone(), 1, PatchSource::Tokens { grid: TOKEN_GRID }, &init);
        m.forward();
        let got = m.read_pos_full();
        assert_eq!(got.len(), seq * d, "[{label}] resampled table is [1 + gh*gw, D]");
        // Class-token row: never part of the patch grid, never resampled.
        for c in 0..d {
            assert_eq!(got[c].to_bits(), init["pos_embed"][c].to_bits(), "[{label}] class pos row changed");
        }
        assert!(got.iter().all(|v| v.is_finite()), "[{label}] resampled table has non-finite entries");
        // A resample onto a different grid cannot reproduce the source rows.
        let src_rows = cfg.native_patches() as usize;
        let same = (0..src_rows).any(|r| {
            (0..d).all(|c| (init["pos_embed"][(1 + r) * d + c] - got[d + c]).abs() < 1e-9)
        });
        assert!(!same, "[{label}] first resampled row equals a source row - the resample did nothing");

        // Constant table -> constant output (the cubic weights sum to 1).
        let mut flat = init.clone();
        flat.insert("pos_embed".into(), vec![0.375f32; cfg.n_positions() as usize * d]);
        let f = ClipVision::new_on(dev.gpu(), cfg.clone(), 1, PatchSource::Tokens { grid: TOKEN_GRID }, &flat);
        f.forward();
        let worst = f.read_pos_full().iter().map(|v| (v - 0.375).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-6, "[{label}] constant table resampled to something else (worst {worst:e})");
    }
}

// ---------------------------------------------------------------------------
// 3. backward
// ---------------------------------------------------------------------------

/// One `ClipVision`, one fixed input, and the fixed proxy direction that turns
/// the tower into a scalar: `L = <r, x_L>`, exactly linear in the output, so
/// `backward()` is seeded with `r` itself.
struct Harness {
    m: ClipVision,
    r: Vec<f32>,
    input: Vec<f32>,
}

impl Harness {
    fn new(gpu: Gpu, cfg: ClipVisionConfig, src: PatchSource, seed: u64) -> Harness {
        let init = clip::init::init_vision_weights(&cfg, seed);
        let m = ClipVision::new_train_on(gpu, cfg.clone(), B, src, &init);
        let input = match src {
            PatchSource::Pixels => clip::init::fixed_pixels(&cfg, B, seed ^ 0x5EED),
            PatchSource::Tokens { grid } => clip::init::fixed_tokens_grid(&cfg, B, grid, seed ^ 0x5EED),
        };
        let r = rand_vec(m.out_len(), seed ^ 0xC11F);
        let h = Harness { m, r, input };
        h.upload();
        h
    }

    fn upload(&self) {
        match self.m.source() {
            PatchSource::Pixels => self.m.set_pixels(&self.input),
            PatchSource::Tokens { .. } => self.m.set_tokens(&self.input),
        }
    }

    /// f64 accumulation: the finite difference is a small difference of two
    /// large-ish sums, and an f32 accumulator's round-off would land straight in
    /// the numerator.
    fn loss(&self) -> f64 {
        self.m.forward();
        self.m.read_output().iter().zip(&self.r).map(|(y, r)| *y as f64 * *r as f64).sum()
    }
}

/// Directional finite differences, in the shape of `gradcheck::directional_check`
/// (which this crate cannot call - `brain-gradcheck` depends on `brain-clip`,
/// so the gate for a NEW tower has to start here and be lifted into
/// `gradcheck::clip` by whoever owns that crate).
///
/// Per tensor: `dirs` random ±1 directions, analytic `<g, v>` against the
/// central difference, keeping the BEST - the same selection rule the shared
/// checker uses, because a single unlucky direction can contract a correct
/// gradient onto ~0.
fn directional(h: &Harness, eps: f32, dirs: usize, seed: u64) -> Vec<(String, f32, f32)> {
    h.m.zero_grads();
    let _ = h.loss();
    h.m.backward(&h.r);
    h.m.poll_wait();

    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    for name in h.m.dispatched_params() {
        let w0 = h.m.read_weight(&name);
        let g = h.m.read_grad(&name);
        let mut best: Option<(f32, f32)> = None;
        for _ in 0..dirs {
            let v: Vec<f32> = (0..w0.len()).map(|_| if rng.next_f32() < 0.5 { -1.0 } else { 1.0 }).collect();
            let analytic: f64 = g.iter().zip(&v).map(|(a, b)| *a as f64 * *b as f64).sum();
            let step = |s: f32| -> f64 {
                let w: Vec<f32> = w0.iter().zip(&v).map(|(a, b)| a + s * eps * b).collect();
                h.m.write_weight(&name, &w);
                h.loss()
            };
            let numeric = (step(1.0) - step(-1.0)) / (2.0 * eps as f64);
            h.m.write_weight(&name, &w0);
            let abs = (analytic - numeric).abs() as f32;
            let rel = abs / (analytic.abs().max(numeric.abs()).max(1e-6) as f32);
            best = Some(match best {
                Some((a, r)) if r <= rel => (a, r),
                _ => (abs, rel),
            });
        }
        let (abs, rel) = best.expect("at least one direction");
        assert!(g.iter().any(|x| *x != 0.0), "{name}: analytic gradient is exactly zero everywhere");
        out.push((name, abs, rel));
    }
    // Restore the forward the caller may inspect afterwards.
    let _ = h.loss();
    out
}

const ATOL: f32 = 4e-3;
const RTOL: f32 = 8e-2;

fn gate(checks: Vec<(String, f32, f32)>, what: &str) {
    let mut worst = 0f32;
    for (name, abs, rel) in &checks {
        println!("  {what:<28} {name:<28} abs {abs:.3e}  rel {rel:.3e}");
        worst = worst.max(*rel);
    }
    let fails: Vec<&(String, f32, f32)> =
        checks.iter().filter(|(_, abs, rel)| *abs > ATOL && *rel > RTOL).collect();
    println!("  {what}: {} tensors, worst rel {worst:.3e}", checks.len());
    assert!(fails.is_empty(), "{what} gradient check failed for {fails:?}");
}

/// **The gate.** The bypass path - a `3x7` token grid the checkpoint's `5x5`
/// position table has to be resampled onto, which is the configuration
/// DeepSeek-OCR actually runs.
///
/// `eps = 5e-4`, not the workspace default `5e-3`: the largest tensor here is
/// `blocks.N.attn.qkv.weight` at 3072 entries, where a ±1 direction at `5e-3` is
/// an L2 step of 0.28 in weight space - outside the region where a softmax is
/// locally linear.
#[brain_testutil::test]
fn clip_vision_tokens_path_grads_match_finite_differences() {
    for (label, dev) in devices() {
        let h = Harness::new(dev.gpu(), tiny(TextAct::QuickGelu), PatchSource::Tokens { grid: TOKEN_GRID }, 7);
        gate(directional(&h, 5e-4, 4, 0x1234), &format!("ClipVision/tokens [{label}]"));
    }
}

/// The `Pixels` path: the same tower plus `conv2d` / `conv2d_dw`, at the
/// checkpoint's native grid.
#[brain_testutil::test]
fn clip_vision_pixels_path_grads_match_finite_differences() {
    for (label, dev) in devices() {
        let h = Harness::new(dev.gpu(), tiny(TextAct::QuickGelu), PatchSource::Pixels, 7);
        gate(directional(&h, 5e-4, 4, 0x1234), &format!("ClipVision/pixels [{label}]"));
    }
}

/// The second activation. `quick_gelu_bwd` standing in for `gelu_erf_bwd` (or
/// the reverse) is a real, otherwise-invisible bug - see
/// `crates/gradcheck/tests/it/gelu_erf_fd.rs`.
#[brain_testutil::test]
fn clip_vision_gelu_erf_grads_match_finite_differences() {
    let h = Harness::new(Dev::CpuJit.gpu(), tiny(TextAct::GeluErf), PatchSource::Tokens { grid: TOKEN_GRID }, 7);
    gate(directional(&h, 5e-4, 4, 0x1234), "ClipVision/gelu_erf [cpu-jit]");
}

/// The gradient w.r.t. the INJECTED tokens - what DeepSeek-OCR's SAM branch
/// needs to keep training through the seam, and the one gradient no parameter
/// check covers.
#[brain_testutil::test]
fn injected_token_gradient_matches_finite_differences() {
    let cfg = tiny(TextAct::QuickGelu);
    let h = Harness::new(Dev::CpuJit.gpu(), cfg, PatchSource::Tokens { grid: TOKEN_GRID }, 7);
    h.m.zero_grads();
    let _ = h.loss();
    h.m.backward(&h.r);
    h.m.poll_wait();
    let g = h.m.read_token_grad();
    assert_eq!(g.len(), h.input.len());

    let eps = 1e-3f32;
    for &i in &[0usize, 37, 129, 400] {
        let probe = |s: f32| -> f64 {
            let mut t = h.input.clone();
            t[i] += s * eps;
            h.m.set_tokens(&t);
            h.loss()
        };
        let numeric = ((probe(1.0) - probe(-1.0)) / (2.0 * eps as f64)) as f32;
        h.upload();
        let (a, n) = (g[i], numeric);
        assert!(
            (a - n).abs() <= ATOL + RTOL * n.abs(),
            "d tokens[{i}]: analytic {a} vs numeric {n}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. the training build does not perturb the forward
// ---------------------------------------------------------------------------

#[brain_testutil::test]
fn training_build_forward_is_identical_to_the_inference_build() {
    let cfg = tiny(TextAct::QuickGelu);
    let init: HashMap<String, Vec<f32>> = clip::init::init_vision_weights(&cfg, 23);
    let tokens = clip::init::fixed_tokens_grid(&cfg, B, TOKEN_GRID, 29);
    let dev = Dev::CpuJit;

    let infer = ClipVision::new_on(dev.gpu(), cfg.clone(), B, PatchSource::Tokens { grid: TOKEN_GRID }, &init);
    infer.set_tokens(&tokens);
    infer.forward();
    let a = infer.read_output();
    assert!(!infer.is_trainable());
    drop(infer);

    let train = ClipVision::new_train_on(dev.gpu(), cfg, B, PatchSource::Tokens { grid: TOKEN_GRID }, &init);
    train.set_tokens(&tokens);
    // TWICE: `vit_block_fwd_cached` accumulates its qkv copy with `axpy`, so a
    // forward that forgot the zero-clear would double the second run.
    train.forward();
    train.forward();
    assert!(train.is_trainable());
    let b = train.read_output();

    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "out[{i}]: inference {x} vs training {y}");
    }
}

// ---------------------------------------------------------------------------
// 5. the tiled GEMM is the naive one's values
// ---------------------------------------------------------------------------

/// A fixture ABOVE `model::vit`'s 128x128 tile floor in every one of a block's
/// four linears, which [`tiny`] deliberately is not: `d_model 128` (so the
/// o-projection's `n` is 128), `mlp 256`, and a `12x12` native grid, i.e.
/// `1 + 144 = 145` rows. Still pairwise-distinct where it can be
/// (`d_model != mlp != n_heads != head_dim`), and `B = 1` so the attention
/// span alignment [`tiny`]'s own doc explains does not constrain it.
fn tiled(act: TextAct) -> ClipVisionConfig {
    ClipVisionConfig {
        shape: gguf::deepseek_ocr_vision::ClipConfig {
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            ffn_hidden: 256,
            patch_size: 2,
            image_size: 24, // native grid 12x12
            n_positions: 145,
            layer_norm_eps: 1e-5,
        },
        act,
        stem: VisionStem::Clip,
    }
}

/// [`CLIP_VISION_PIPELINES`] with the tiled GEMM withheld, and otherwise
/// entry-for-entry the same list in the same order - so a tower built on it
/// differs from the shipped one in exactly one way: `vit_block_fwd_cached`'s
/// `kernel_index("matmul_reg3")` finds nothing and records the naive `matmul`
/// dispatch the tower recorded before that row existed.
///
/// A `'static` slice with a stable address, so `gpu_core::testgpu::dev` pools
/// it as its own kernel set on the one shared test device rather than building
/// a second physical one.
fn reference_pipelines() -> &'static [(&'static str, &'static str)] {
    static REF: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    REF.get_or_init(|| CLIP_VISION_PIPELINES.iter().filter(|(n, _)| *n != "matmul_reg3").copied().collect()).as_slice()
}

/// **The gate the tiled GEMM is adopted under.** `matmul_reg3` tiles the
/// OUTPUT, never `k` - each thread still contracts the whole `k` axis in order
/// into its own accumulator - so on a GPU it is the same sum in the same order
/// as `matmul`, and on the CPU JIT both names route to the one native AVX2
/// GEMM (`backend-cpu` treats them as one equivalence class). Either way the
/// tower's output must be equal BIT FOR BIT, not close: this kernel sits under
/// every model that drives `ClipVision` (DeepSeek-OCR's DeepEncoder, LLaVA),
/// and "agrees to five decimals" is not a property their own real-weight
/// parity gates could absorb.
#[brain_testutil::test]
fn the_tiled_gemm_is_bit_identical_to_the_naive_one() {
    let cfg = tiled(TextAct::GeluErf);
    let init = clip::init::init_vision_weights(&cfg, 41);
    let native = (cfg.native_grid(), cfg.native_grid());
    let tokens = clip::init::fixed_tokens_grid(&cfg, 1, native, 43);

    for (label, dev) in devices() {
        let tiled_tower = ClipVision::new_on(dev.gpu(), cfg.clone(), 1, PatchSource::Tokens { grid: native }, &init);
        tiled_tower.set_tokens(&tokens);
        tiled_tower.forward();
        let a = tiled_tower.read_output();
        drop(tiled_tower);

        let ref_gpu = match dev {
            Dev::Default => gpu_core::testgpu::dev(reference_pipelines()),
            Dev::CpuJit => Gpu::new_cpu(reference_pipelines()),
        };
        let naive = ClipVision::new_on(ref_gpu, cfg.clone(), 1, PatchSource::Tokens { grid: native }, &init);
        naive.set_tokens(&tokens);
        naive.forward();
        let b = naive.read_output();

        assert_eq!(a.len(), b.len(), "[{label}] output length");
        assert!(a.iter().any(|v| v.abs() > 1e-4), "[{label}] tower output is ~zero - the case proves nothing");
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "[{label}] out[{i}]: matmul_reg3 {x} vs matmul {y}");
        }
    }
}

/// One host gradient-descent step must reduce the same proxy objective the
/// gradient was taken of. A backward whose sign or scale is wrong passes a
/// finite-difference check that compares it against nothing else.
#[brain_testutil::test]
fn a_gradient_step_reduces_the_proxy_objective() {
    let h = Harness::new(Dev::CpuJit.gpu(), tiny(TextAct::QuickGelu), PatchSource::Tokens { grid: TOKEN_GRID }, 31);
    let l0 = h.loss();
    h.m.zero_grads();
    h.m.backward(&h.r);
    h.m.poll_wait();

    let names = h.m.dispatched_params();
    let gnorm: f32 = names
        .iter()
        .map(|k| h.m.read_grad(k).iter().map(|g| g * g).sum::<f32>())
        .sum::<f32>()
        .sqrt();
    assert!(gnorm > 1e-3, "gradient is ~zero (norm {gnorm}) - nothing was written");
    let lr = 1e-2 / gnorm;
    for k in &names {
        let w = h.m.read_weight(k);
        let g = h.m.read_grad(k);
        let stepped: Vec<f32> = w.iter().zip(&g).map(|(w, g)| w - lr * g).collect();
        h.m.write_weight(k, &stepped);
    }
    let l1 = h.loss();
    eprintln!("proxy loss {l0:.6} -> {l1:.6} (grad norm {gnorm:.4})");
    assert!(l1 < l0, "a descent step did not decrease the loss: {l0} -> {l1}");
}

// ---------------------------------------------------------------------------
// 6. the SigLIP stem
// ---------------------------------------------------------------------------

/// A SigLIP-stem tower at [`tiny`]'s block dimensions: no class token, so the
/// `4x4` native grid is the whole sequence (16 rows, `16*32 = 512 = 8*64`
/// floats per sample - the `B = 2` span alignment [`tiny`] documents).
fn tiny_siglip(act: TextAct) -> ClipVisionConfig {
    ClipVisionConfig {
        shape: gguf::deepseek_ocr_vision::ClipConfig {
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            ffn_hidden: 20,
            patch_size: 2,
            image_size: 8, // native grid 4x4
            n_positions: 16,
            layer_norm_eps: 1e-6,
        },
        act,
        stem: VisionStem::Siglip,
    }
}

/// `LayerNorm` over the last axis of a `[rows, d]` host matrix, f64.
fn host_layernorm(x: &[f64], d: usize, g: &[f32], b: &[f32], eps: f64) -> Vec<f64> {
    let mut out = vec![0f64; x.len()];
    for (row, o) in x.chunks(d).zip(out.chunks_mut(d)) {
        let mean = row.iter().sum::<f64>() / d as f64;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..d {
            o[c] = (row[c] - mean) * inv * g[c] as f64 + b[c] as f64;
        }
    }
    out
}

/// `x @ W^T + b` for a `[rows, k]` host matrix and a `[n, k]` weight, f64.
fn host_linear(x: &[f64], k: usize, w: &[f32], b: &[f32]) -> Vec<f64> {
    let n = b.len();
    let rows = x.len() / k;
    let mut out = vec![0f64; rows * n];
    for r in 0..rows {
        for o in 0..n {
            let wr = &w[o * k..(o + 1) * k];
            out[r * n + o] = b[o] as f64 + x[r * k..(r + 1) * k].iter().zip(wr).map(|(a, w)| a * *w as f64).sum::<f64>();
        }
    }
    out
}

/// The whole SigLIP tower on the host in f64, written out from the reference
/// (`siglip_vit.VisionTransformer.forward_features`): biased patch conv,
/// per-patch learned positions, pre-LN blocks with bidirectional MHA and a
/// tanh-GELU MLP, then the final `norm`. Shares no code with the device graph.
fn host_siglip(cfg: &ClipVisionConfig, w: &HashMap<String, Vec<f32>>, b: u32, px: &[f32]) -> Vec<f32> {
    let (d, g) = (cfg.d_model() as usize, cfg.native_grid() as usize);
    let (heads, mlp) = (cfg.heads() as usize, cfg.mlp_hidden() as usize);
    let (np, hd, eps) = (g * g, d / heads, cfg.eps() as f64);
    let conv = host_patch_tokens(cfg, b, px, &w["patch_embed.weight"]);
    let mut x: Vec<f64> = conv
        .iter()
        .enumerate()
        .map(|(i, &v)| v as f64 + w["patch_embed.bias"][i % d] as f64 + w["pos_embed"][i % (np * d)] as f64)
        .collect();
    let gelu_tanh = |v: f64| 0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh());
    for l in 0..cfg.layers() {
        let wt = |leaf: &str| &w[&format!("blocks.{l}.{leaf}")];
        let ln1 = host_layernorm(&x, d, wt("norm1.weight"), wt("norm1.bias"), eps);
        let qkv = host_linear(&ln1, d, wt("attn.qkv.weight"), wt("attn.qkv.bias"));
        let mut ctx = vec![0f64; x.len()];
        for si in 0..b as usize {
            for h in 0..heads {
                let at = |t: usize, part: usize, c: usize| qkv[(si * np + t) * 3 * d + part * d + h * hd + c];
                for qi in 0..np {
                    let scores: Vec<f64> = (0..np)
                        .map(|ki| (0..hd).map(|c| at(qi, 0, c) * at(ki, 1, c)).sum::<f64>() / (hd as f64).sqrt())
                        .collect();
                    let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = scores.iter().map(|v| (v - mx).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for c in 0..hd {
                        ctx[(si * np + qi) * d + h * hd + c] = (0..np).map(|ki| e[ki] / z * at(ki, 2, c)).sum();
                    }
                }
            }
        }
        let proj = host_linear(&ctx, d, wt("attn.proj.weight"), wt("attn.proj.bias"));
        let res: Vec<f64> = x.iter().zip(&proj).map(|(a, b)| a + b).collect();
        let ln2 = host_layernorm(&res, d, wt("norm2.weight"), wt("norm2.bias"), eps);
        let h: Vec<f64> = host_linear(&ln2, d, wt("mlp.fc1.weight"), wt("mlp.fc1.bias")).into_iter().map(gelu_tanh).collect();
        let fc2 = host_linear(&h, mlp, wt("mlp.fc2.weight"), wt("mlp.fc2.bias"));
        x = res.iter().zip(&fc2).map(|(a, b)| a + b).collect();
    }
    host_layernorm(&x, d, &w["post_norm.weight"], &w["post_norm.bias"], eps).iter().map(|&v| v as f32).collect()
}

/// **The stem is SigLIP's, not CLIP's with pieces switched off.** Against the
/// independent host tower: one row per patch (no class token), the conv bias
/// and per-patch position rows added, and the final LayerNorm applied - on
/// both backends. A stem that kept the class row, dropped the bias or skipped
/// the post-norm fails the length check or lands orders of magnitude outside
/// the tolerance.
#[brain_testutil::test]
fn siglip_stem_matches_the_host_reference() {
    let cfg = tiny_siglip(TextAct::GeluTanh);
    let init = clip::init::init_vision_weights(&cfg, 61);
    let px = clip::init::fixed_pixels(&cfg, B, 67);
    let want = host_siglip(&cfg, &init, B, &px);

    for (label, dev) in devices() {
        let m = ClipVision::new_on(dev.gpu(), cfg.clone(), B, PatchSource::Pixels, &init);
        assert_eq!(m.seq_len(), cfg.native_patches(), "[{label}] a SigLIP sequence is the patches alone");
        m.set_pixels(&px);
        m.forward();
        let got = m.read_output();
        assert_eq!(got.len(), want.len(), "[{label}] output is [B*patches, D]");
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-4, "[{label}] SigLIP tower differs from the host reference by {worst:e}");
    }
}

/// The SigLIP stem's backward - the conv bias, the per-patch position rows and
/// the post-norm are all new adjoints - through the pixels path at the exact
/// GELU DeepSeek-VL and Janus run.
#[brain_testutil::test]
fn siglip_pixels_path_grads_match_finite_differences() {
    for (label, dev) in devices() {
        let h = Harness::new(dev.gpu(), tiny_siglip(TextAct::GeluErf), PatchSource::Pixels, 71);
        gate(directional(&h, 5e-4, 4, 0x5161), &format!("ClipVision/siglip pixels [{label}]"));
    }
}

/// The tanh-GELU arm (Moondream's `gelu_approx`), through the injected-token
/// path: `gelu_bwd` must be the adjoint the forward slot's `gelu` needs.
#[brain_testutil::test]
fn siglip_gelu_tanh_grads_match_finite_differences() {
    let h = Harness::new(Dev::CpuJit.gpu(), tiny_siglip(TextAct::GeluTanh), PatchSource::Tokens { grid: (4, 4) }, 73);
    gate(directional(&h, 5e-4, 4, 0x5162), "ClipVision/siglip gelu_tanh [cpu-jit]");
}

/// **The dynamic-batch encoder computes the resident graph's function.** A
/// weights-only build has no graph of its own; `encode(b, ..)` records one for
/// the batch it is handed, over shared per-block scratch instead of the
/// resident graph's per-block activation cache - bit-identical on the GPU, for
/// both stems. And a per-sample run must reproduce its rows of the batched one
/// bit for bit on either backend - each sample is its own attention span.
#[brain_testutil::test]
fn encode_at_any_batch_is_the_resident_forward() {
    for cfg in [tiny_siglip(TextAct::GeluTanh), tiny(TextAct::QuickGelu)] {
        let stem = cfg.stem;
        let init = clip::init::init_vision_weights(&cfg, 79);
        let px = clip::init::fixed_pixels(&cfg, B, 83);
        for (label, dev) in devices() {
            let resident = ClipVision::new_on(dev.gpu(), cfg.clone(), B, PatchSource::Pixels, &init);
            resident.set_pixels(&px);
            resident.forward();
            let want = resident.read_output();
            drop(resident);

            let enc = ClipVision::new_encoder_on(dev.gpu(), cfg.clone(), PatchSource::Pixels, &init);
            let got = enc.encode(B, &px);
            assert_eq!(got.len(), want.len(), "[{label}] {stem:?}: encode output length");
            match dev {
                // Same kernels, same per-span dispatch shape: the same bits.
                Dev::Default => assert!(got == want, "[{label}] {stem:?}: encode is not bit-identical to the resident forward"),
                // On `backend-cpu`, `matmul_rows` (the shared builder's GEMM)
                // and `matmul` (the cached one's) are two implementations with
                // two summation orders - see `model::vit::gemm_step`.
                Dev::CpuJit => {
                    let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(worst < 1e-5, "[{label}] {stem:?}: encode differs from the resident forward by {worst:e}");
                }
            }

            let per = px.len() / B as usize;
            let rows = got.len() / B as usize;
            for si in 0..B as usize {
                let one = enc.encode(1, &px[si * per..(si + 1) * per]);
                assert_eq!(one, got[si * rows..(si + 1) * rows], "[{label}] {stem:?}: sample {si} differs when batched");
            }
        }
    }
}
