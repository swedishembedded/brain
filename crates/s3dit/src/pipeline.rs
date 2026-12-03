// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! End-to-end Z-Image **text-to-image**: the individually-validated components
//! (Qwen-4B encoder, the S³-DiT, the FLUX VAE, the flow-match scheduler) wired
//! into one `generate`, following the diffusers `ZImagePipeline.__call__` recipe:
//!
//!   1. chat-template + tokenize the prompt, Qwen-4B → `hidden_states[-2]` (the
//!      caption features the DiT conditions on);
//!   2. a seeded Gaussian latent `[16, 1, H/8, W/8]`;
//!   3. an 8-step flow-match Euler sampler over the DiT — each step the DiT
//!      predicts velocity at `t = (1000 - t_sched)/1000`, the scheduler advances
//!      `x += (σ_next − σ)·v`; dynamic-shifted sigmas (mu from the sequence length);
//!   4. VAE decode of `latent/scaling + shift` → RGB, `[-1,1] → [0,1]`.
//!
//! Heavy compute stays on the GPU: the encoder runs INFERENCE-ONLY (Frozen, ~16 GB
//! weights — no train buffers) then drops; the DiT samples in int8 (13 GB); the VAE
//! decodes on-device. Peak VRAM is one model at a time — all under a 24 GB P40.
//! Models load sequentially and drop before the next, so peak VRAM is one model.

use std::collections::HashMap;

use data::qwen_tokenizer::QwenBpe;
use data::Tokenizer;
use diffusion::{default_z_image_sigmas, FlowMatchConfig, FlowMatchEulerScheduler};
use qwen3::{Qwen, QwenConfig, Shard, IGNORE};
use vae::{VaeConfig, VaeDecoder, VaeEncoder};

use crate::block::AttentionMode;
use crate::import::import_comfy;
use crate::{ZImageConfig, ZImageDitI8, ZImageDitShard, ZImageDitWindowed};

/// Qwen `<|endoftext|>` — the pad id the masked caption-encoder path uses
/// (same id `flux2::pipeline::PAD_TOKEN` uses for the same tokenizer family).
const PAD_TOKEN: u32 = 151643;

/// The whole Qwen-4B encoder's int8 DP4A device footprint - [`Encoder::Gpu8`]'s
/// own doc measures it at ~9.5 GB resident; rounded up here for the placement
/// seam's headroom, which already reserves 1 GiB per card on top of this.
const ENCODER_GPU8_BYTES: u64 = 10 << 30;

/// Blocks of the main stack the fp32 single-GPU window keeps resident unless a
/// caller asks for more (see [`Tuning::window_blocks`]).
pub const DEFAULT_WINDOW_BLOCKS: u32 = 2;

/// How a Z-Image pipeline is placed and which kernels it records: the
/// per-request knobs of `crate::caps`' generating actions, threaded from the
/// action down to every build site. [`Default`] is the automatic behaviour.
///
/// Every field changes what gets built, so a resident keys its instance on
/// [`Tuning::key`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// The card that hosts the Qwen-4B encoder. `None` lets the placement plan
    /// choose (and, on a box without room, falls back to the CPU encoder).
    pub encoder_gpu: Option<u32>,
    /// Keep the int8 encoder resident even when it shares the DiT's card (a
    /// box with room for both), instead of building it per call.
    pub encoder_resident: bool,
    /// Opt-in fp32 encoder split across the encoder card and the DiT's card
    /// (needs a large-binding / ReBAR card; it does not fit two P40s). Ignored
    /// for the fp32 DiT.
    pub encoder_fp32_split: bool,
    /// Layer at which the fp32 encoder split cuts; `None` is about two thirds
    /// of the layers.
    pub encoder_cut: Option<u32>,
    /// Main-stack blocks the fp32 single-GPU decode window keeps resident
    /// (>= 1). The default keeps the window's own device footprint small
    /// (~1.4 GB at Z-Image-Turbo's real shape - dim 3840, hidden 10240)
    /// regardless of model size, at the cost of reloading every other block
    /// once per denoise step.
    pub window_blocks: u32,
    /// Which self-attention the DiT records.
    pub attention: AttentionMode,
}

impl Default for Tuning {
    fn default() -> Tuning {
        Tuning { encoder_gpu: None, encoder_resident: false, encoder_fp32_split: false, encoder_cut: None, window_blocks: DEFAULT_WINDOW_BLOCKS, attention: AttentionMode::Auto }
    }
}

impl Tuning {
    /// A string with no `:` that names exactly this tuning, for a resident's
    /// instance key; [`Tuning::from_key`] is its inverse.
    pub fn key(&self) -> String {
        let opt = |v: Option<u32>| v.map_or("-".to_string(), |v| v.to_string());
        format!(
            "enc={},res={},split={},cut={},win={},attn={}",
            opt(self.encoder_gpu),
            u8::from(self.encoder_resident),
            u8::from(self.encoder_fp32_split),
            opt(self.encoder_cut),
            self.window_blocks,
            self.attention.as_str()
        )
    }

    /// The tuning [`Tuning::key`] named, or `None` for a string that is not one.
    pub fn from_key(key: &str) -> Option<Tuning> {
        let mut t = Tuning::default();
        for part in key.split(',') {
            let (name, value) = part.split_once('=')?;
            let opt = |v: &str| if v == "-" { Some(None) } else { v.parse().ok().map(Some) };
            match name {
                "enc" => t.encoder_gpu = opt(value)?,
                "res" => t.encoder_resident = value == "1",
                "split" => t.encoder_fp32_split = value == "1",
                "cut" => t.encoder_cut = opt(value)?,
                "win" => t.window_blocks = value.parse().ok()?,
                "attn" => t.attention = AttentionMode::parse(value).ok()?,
                _ => return None,
            }
        }
        Some(t)
    }
}

/// What a [`HotPipeline`] is built for: the shape that fixes its graphs, the
/// precision, an optional LoRA adapter, and the [`Tuning`].
#[derive(Clone, Debug)]
pub struct BuildSpec<'a> {
    pub width: u32,
    pub height: u32,
    /// Caption-token capacity (see [`DEFAULT_CAP_LEN`]).
    pub cap_len: u32,
    /// fp32 DiT instead of int8 (see [`Opts::hifi`]).
    pub hifi: bool,
    /// A saved LoRA adapter: applied beside the int8 matmuls on an int8 DiT,
    /// folded into the weights of an fp32 one.
    pub adapter: Option<&'a str>,
    pub tuning: Tuning,
}

/// The caption-token **capacity** a Z-Image pipeline is built for when a caller
/// names none (the `cap_len` param of `crate::caps`'s `text2image` /
/// `lora_train`).
///
/// A build-time capacity, not a per-request length: every stage graph is
/// recorded once over `n_img + cap_len` joint tokens, so one resident answers
/// any prompt without rebuilding. A prompt under it is masked-padded; a prompt
/// OVER it is refused by name ([`fit_caption`]), never conditioned on a prefix.
///
/// 512 because real descriptive prompts run into the hundreds of tokens: one
/// paragraph of scene description (~1.5 kB of English) measures **324** ids
/// through this model's own Qwen chat template, and the capacity this replaces
/// (64) conditioned such a prompt on roughly its first sentence. 512 clears
/// perf-number: capacity headroom arithmetic over a token count, not a timing
/// that with ~58% headroom and stays cheap, because `cap_len` reaches the DiT
/// only through `ntot = n_img + cap_len` and `n_img` is 4096 at 1024x1024 - so
/// 64 -> 512 grows the quadratic joint sequence by 11%, not by a multiple.
pub const DEFAULT_CAP_LEN: u32 = 512;

/// Denoising-step ceiling, enforced in [`HotPipeline::generate`] before the
/// sampling loop. Not invented here: it is the exact `.max(150.0)`
/// `crates/s3dit/src/caps.rs`'s own `steps` `ParamSpec` already declares (and
/// `crates/flux2/src/pipeline.rs`'s own `MAX_STEPS` mirrors) - previously only
/// advertised in the capability manifest for discovery UIs
/// (`capability::ActionSpec::validate` never reads `ParamSpec::min`/`max`),
/// never actually checked, so `steps(u32::MAX)` reached the sampling loop
/// unrefused.
pub const MAX_STEPS: u32 = 150;

/// The largest caption capacity `cfg` can be built for over `n_frames` latent
/// frames.
///
/// Caption token `i` takes RoPE id `1+i` on axis 0 and image row `f` takes
/// `cap_len+1+f`, so every id must land inside the axis-0 table (`axes_lens[0]`,
/// which is 1536 at Z-Image-Turbo's shape). `dit::rope::tables_for_ids` enforces that
/// with an assert, i.e. a panic in the middle of a multi-gigabyte build, which
/// is why [`check_cap_len`] rejects an impossible capacity up front instead.
///
/// The binding id is the IMAGE stream's: over `n_frames` frames the last one
/// used is `cap_len + n_frames`, so the last capacity that fits is
/// `axes_lens[0] − n_frames − 1`, not `axes_lens[0] − n_frames`. Dropping that
/// `− 1` advertised a maximum that panicked the very assert this exists to
/// replace - and did so through the `cap_len` param AND through any
/// image2image/inpaint/outpaint prompt that happened to tokenize to exactly
/// that length, since those derive `cap_len` from the prompt itself.
pub fn max_cap_len(cfg: &ZImageConfig, n_frames: u32) -> u32 {
    cfg.axes_lens[0].saturating_sub(n_frames.max(1) + 1)
}

/// The largest `(width, height)` in pixels `cfg`'s image-axis RoPE tables can
/// address.
///
/// An image token at latent row `hi`, column `wi` takes RoPE id `hi` on axis 1
/// and `wi` on axis 2, and a `px`-pixel side yields `px / (8 · patch_size)` of
/// them (the VAE's stride-8 downsample, then the DiT's own patch). So the last
/// id used on each axis is one below that count, and it must land inside
/// `axes_lens[1]` / `axes_lens[2]` - 512 patches, i.e. 8192 px, at
/// Z-Image-Turbo's shape.
pub fn max_image_size(cfg: &ZImageConfig) -> (u32, u32) {
    let per_token = 8 * cfg.patch_size;
    (cfg.axes_lens[2] * per_token, cfg.axes_lens[1] * per_token)
}

/// Reject an output size this DiT cannot be built for, before any weight is
/// read: [`max_image_size`]'s RoPE bound, plus the `8 · patch_size` (16 px)
/// grid the VAE downsample and the patchify step share.
///
/// The grid rule was checked and the RoPE bound was not, so a perfectly valid
/// multiple of 16 one step past the table (8208 at Turbo's shape) reached
/// `dit::rope::tables_for_ids` and asserted there - the same panic-instead-of-
/// error [`check_cap_len`] exists to prevent on the caption axis.
pub fn check_image_size(cfg: &ZImageConfig, width: u32, height: u32) -> Result<(), String> {
    let per_token = 8 * cfg.patch_size;
    if width == 0 || height == 0 || !width.is_multiple_of(per_token) || !height.is_multiple_of(per_token) {
        return Err(format!("z-image: width/height must be positive multiples of {per_token} (got {width}x{height})"));
    }
    let (mw, mh) = max_image_size(cfg);
    if width > mw || height > mh {
        return Err(format!(
            "z-image: {width}x{height} exceeds this DiT's addressable size of {mw}x{mh} (its image RoPE tables are {}x{} latent patches long)",
            cfg.axes_lens[2], cfg.axes_lens[1]
        ));
    }
    Ok(())
}

/// Every build-shape check a Z-Image pipeline makes before it reads a single
/// weight, callable on its own.
///
/// A caller that already holds resident weights runs this FIRST: `crate::caps`'
/// hot cache must drop a ~20 GB pipeline before it can build its replacement
/// (two do not fit one card), so a request that can never be served has to be
/// refused before that point, or one bad `cap_len` costs every caller after it
/// a full reload.
pub fn check_build_shape(dit_path: &str, width: u32, height: u32, cap_len: u32) -> Result<(), String> {
    let cfg = dit_config(dit_path, &Tuning::default());
    check_image_size(&cfg, width, height)?;
    check_cap_len(&cfg, cap_len, 1)
}

/// Reject a caption capacity this DiT cannot be built for, before any weight is
/// read. See [`max_cap_len`] for the bound.
pub fn check_cap_len(cfg: &ZImageConfig, cap_len: u32, n_frames: u32) -> Result<(), String> {
    let max = max_cap_len(cfg, n_frames);
    match cap_len {
        0 => Err("z-image: cap_len must be at least 1 caption token".to_string()),
        c if c > max => Err(format!("z-image: cap_len {c} exceeds this DiT's caption capacity of {max} (axis-0 RoPE table is {} long)", cfg.axes_lens[0])),
        _ => Ok(()),
    }
}

/// Fit an encoded caption to a pipeline built for `cap_len` tokens: masked-pad
/// it out to the capacity, or REFUSE. Returns `(padded ids, true content
/// length)` - the pad rows past `content` are excluded as attention keys, so
/// the caption features never depend on how many pads the encoder saw.
///
/// Refusing is the contract, not an inconvenience. A caption that does not fit
/// used to be truncated with a printed warning, which silently conditioned the
/// image on a PREFIX of what the user asked for - the same failure `qwen3vl`'s
/// visual-token capacity refuses by name rather than cropping. The capacity is
/// a build-time property, so the caller's recourse is a bigger `cap_len` (which
/// rebuilds the graphs) or a shorter prompt; both are named in the message.
pub fn fit_caption(mut tokens: Vec<u32>, cap_len: usize) -> Result<(Vec<u32>, usize), String> {
    if tokens.len() > cap_len {
        return Err(format!(
            "z-image: this prompt is {} caption tokens but this pipeline was built for cap_len {cap_len}; \
             raise 'cap_len' (a build-time capacity - a larger one rebuilds the pipeline) or shorten the prompt",
            tokens.len()
        ));
    }
    let content = tokens.len();
    tokens.resize(cap_len, PAD_TOKEN);
    Ok((tokens, content))
}

/// Reject a step count past [`MAX_STEPS`], before the sampling loop runs.
pub fn check_steps(steps: u32) -> Result<(), String> {
    if steps > MAX_STEPS {
        return Err(format!("steps {steps} exceeds the maximum of {MAX_STEPS} denoising steps"));
    }
    Ok(())
}

/// Filesystem locations of the four Z-Image components (never hard-coded -
/// from the resolved assembly, [`Paths::from_assembly`]).
#[derive(Clone, Debug)]
pub struct Paths {
    pub dit: String,
    pub vae: String,
    pub qwen: String,
    pub tokenizer: String,
}

impl Paths {
    /// Build `Paths` from an already-resolved [`capability::Assembly`]
    /// ([`brain_modelstore::resolve::resolve`]'s `Resolution::Resolved`
    /// output) - no environment involved. A missing role should be
    /// unreachable in practice (`resolve` only ever returns `Resolved` once
    /// every required role is filled), but this must name it rather than
    /// panic if it somehow isn't - see `flux2::pipeline::Paths::
    /// from_assembly`, the pattern this mirrors exactly. `qwen` is the role
    /// named `text_encoder` in [`crate::spec::S3ditSpec::roles`].
    pub fn from_assembly(assembly: &capability::Assembly) -> Result<Paths, String> {
        let get = |role: &str| -> Result<String, String> {
            assembly
                .roles
                .get(role)
                .map(|p| p.to_string_lossy().into_owned())
                .ok_or_else(|| format!("s3dit: assembly '{}' has no {role} role", assembly.id))
        };
        Ok(Paths { dit: get("dit")?, vae: get("vae")?, qwen: get("text_encoder")?, tokenizer: get("tokenizer")? })
    }
}

/// Read a component's tensors from `path`: a single safetensors file, or an
/// HF-style directory (single `model.safetensors` or a sharded
/// `model.safetensors.index.json` + `model-*.safetensors` set) --
/// `crates/flux2/src/pipeline.rs` already gives its text-encoder path this
/// leniency; every Z-Image component gets it too, so a directly-fetched HF
/// `Tongyi-MAI/Z-Image-Turbo` tree (each component its own subdirectory,
/// `transformer/`/`text_encoder/` sharded) loads with no repacking.
fn read_component_tensors(path: &str) -> Result<Vec<checkpoint::safetensors::StTensor>, String> {
    let p = std::path::Path::new(path);
    if p.is_dir() {
        checkpoint::safetensors::read_model_dir(p)
    } else {
        checkpoint::safetensors::read(path)
    }
}

/// The streaming sibling of [`read_component_tensors`]: open the same single
/// file or HF-style directory as a header-only mmap
/// (`checkpoint::weightio::WeightReader`) — no tensor bytes read. Used for the
/// encoder and the int8 DiT build (with or without an adapter, which runs
/// beside the matmul and never touches the weights), whose weights stream straight to
/// the device one at a time; [`read_component_tensors`] stays for the VAE
/// (168 MB, not the acute OOM) and the fp32 LoRA-adapter-folding path, which
/// mutates weights in place and therefore needs them all in host memory
/// regardless of how they were read.
fn open_component(path: &str) -> Result<checkpoint::weightio::WeightReader, String> {
    let p = std::path::Path::new(path);
    if p.is_dir() {
        checkpoint::weightio::WeightReader::open_hf_dir(p).map_err(|e| e.to_string())
    } else {
        checkpoint::weightio::WeightReader::open(path).map_err(|e| e.to_string())
    }
}

/// Generation options.
pub struct Opts {
    pub steps: u32,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    /// High-fidelity DiT: `false` = int8 on one P40 (~13 GB, cosine 0.99, fast);
    /// `true` = full-precision fp32 sharded across both P40s (higher fidelity, no
    /// quantisation error, needs 2 GPUs).
    pub hifi: bool,
    /// Placement and kernel choices for the per-call DiT/encoder builds.
    pub tuning: Tuning,
}

/// The sampler's starting state: `(latent, first scheduler step, inpaint mask
/// in latent space, the VAE-encoded init latent)`. The last two are `None` for
/// a plain text2image run, which starts from pure noise at step 0.
type LatentInit = (Vec<f32>, usize, Option<Vec<f32>>, Option<Vec<f32>>);

/// The denoiser backend chosen by [`Opts::hifi`]. All three expose the same
/// `forward(latent, cap, t)`; the sampler is identical either way.
enum DitEngine {
    I8(Box<ZImageDitI8>),
    Shard(Box<ZImageDitShard>),
    /// fp32 on a box with fewer than 2 GPUs: `ZImageDitShard` is
    /// unconditionally 2-GPU and fails outright there ("need 2 discrete
    /// GPUs, found 0"), so the single-GPU path streams the main layer stack
    /// through a weight window instead of sharding it. `dit_path`/`cfg` are
    /// kept so `forward` can hand the window a *fresh* streaming source
    /// every call — the same checkpoint `build_from_source` opened, since a
    /// rotating slot's miss must be able to re-read it an unbounded number
    /// of calls later.
    Windowed { dit: Box<ZImageDitWindowed>, dit_path: String, cfg: ZImageConfig },
}

/// The fp32 ("hifi") DiT needs 2 GPUs to shard (`ZImageDitShard`) OR a
/// weight window on 1 (`ZImageDitWindowed`) — a real machine-shape fact
/// (how many GPUs actually exist), never a size heuristic, mirroring
/// `pipeline::default_bulk_gpu`'s identical reasoning for the encoder.
pub fn hifi_needs_window(gpu_count: usize) -> bool {
    gpu_count < 2
}

/// The real fp32 ("hifi") cost the residency layer should budget against —
/// `(vram_bytes, ram_bytes)` — computed from the SAME machine-shape decision
/// (`hifi_needs_window`) and the SAME per-block shape `ZImageDitWindowed`
/// actually allocates, not a separate hardcoded guess: the number the
/// scheduler budgets and the number the code allocates must be the same
/// expression, or a claim like "fp32 needs 24 GB" silently outlives the
/// windowed engine that made it false on a one-GPU box.
///
/// `ram_bytes` is the CPU-resident fp32 Qwen-4B encoder's footprint (~16 GB,
/// measured — `pipeline.rs`'s own doc comments quote this figure for the
/// CPU-resident case throughout): today the hifi path always builds the
/// encoder on CPU regardless of GPU count (a separate, narrower gap from
/// the one `hifi_needs_window` closes — the int8 path's analogous default
/// was fixed by `default_bulk_gpu`, hifi's was not, in this session).
pub fn hifi_cost_bytes(gpu_count: usize, window_blocks: u32) -> (u64, u64) {
    const ENCODER_RAM: u64 = 16 << 30;
    if !hifi_needs_window(gpu_count) {
        return (24 << 30, ENCODER_RAM); // unchanged: ZImageDitShard, 2 GPUs
    }
    (windowed_dit_vram_bytes(&ZImageConfig::turbo(), window_blocks), ENCODER_RAM)
}

/// VRAM for `window` main-stack blocks plus the fully-resident refiners, at
/// `cfg`'s real block shape — the exact element counts
/// [`crate::block::BlockWeights::alloc`]/[`crate::block::NormBufs::alloc`]
/// allocate (`wq`/`wk`/`wv`/`wo`: `dim×dim`; `nq`/`nk`: `head_dim`;
/// `w1`/`w2`/`w3`: `hidden×dim`; plus `NormBufs`'s four `dim`-sized
/// buffers), all `f32`. `overhead` is a generous flat allowance for the
/// residual/cos-sin/Scratch buffers next to the weights at Z-Image-Turbo's
/// real shape (dim 3840) — not a byte-exact derivation of every kernel's
/// intermediate buffer.
fn windowed_dit_vram_bytes(cfg: &ZImageConfig, window: u32) -> u64 {
    let bd = cfg.block_dims();
    let (dim, hidden, head_dim) = (bd.dim as u64, bd.hidden as u64, bd.head_dim as u64);
    let per_block_elems = 4 * dim * dim + 2 * head_dim + 3 * hidden * dim + 4 * dim;
    let per_block_bytes = per_block_elems * 4;
    let refiner_blocks = 2 * cfg.n_refiner_layers as u64; // noise + context, fully resident
    let window = (window as u64).min(cfg.n_layers as u64);
    let overhead = 256u64 << 20;
    per_block_bytes * (refiner_blocks + window) + overhead
}

/// The dominant term of a plain-int8 [`crate::DitI8Cache`]'s host bytes at
/// `cfg`'s shape — the packed int8 weights (`wq`/`wk`/`wv`/`wo`/`w1`/`w2`/`w3`,
/// 1 byte/element once packed), leaving out the much smaller per-row f32
/// scales and norm arrays. Not bit-exact like [`windowed_dit_vram_bytes`]
/// (that one backs a hard device-fit decision; this one backs an
/// observability/estimate number) — real and order-of-magnitude correct is
/// the bar: `ResidentModel::estimate_at(Warm)` reporting `0` for an
/// instance that actually retained ~5 GB would be a worse lie than a
/// slightly-approximate few-GB figure.
pub fn int8_cache_bytes_estimate(cfg: &ZImageConfig) -> u64 {
    let bd = cfg.block_dims();
    let (dim, hidden) = (bd.dim as u64, bd.hidden as u64);
    let packed_per_block = 4 * dim * dim + 3 * hidden * dim;
    let blocks = cfg.n_layers as u64 + 2 * cfg.n_refiner_layers as u64;
    packed_per_block * blocks
}

/// Image tokens at `width×height`: one token is `8·patch_size` pixels per
/// side (the VAE's stride-8 downsample, then the DiT's own patch) - the same
/// `per_token` [`max_image_size`]/[`check_image_size`] use, so a caller never
/// re-derives this ratio.
fn image_token_count(cfg: &ZImageConfig, width: u32, height: u32) -> u64 {
    let per_token = (8 * cfg.patch_size) as u64;
    (width as u64 / per_token) * (height as u64 / per_token)
}

/// The plain-int8 DiT's device footprint FOR PLACEMENT: [`int8_cache_bytes_estimate`]'s
/// weights plus a scratch allowance for the forward's activation buffers, which
/// that function deliberately omits (see its own doc - it backs an
/// observability estimate, not a hard device-fit decision; this one now backs
/// one, so it cannot leave the dominant scratch term out the way that one does).
///
/// Not byte-exact - `windowed_dit_vram_bytes`'s own "generous flat overhead"
/// is this file's established bar for a placement-facing number, and this
/// follows it: **8 dim-wide fp32 buffers per token** (residual stream, plus
/// attention Q/K/V/out and FFN intermediate scratch a block holds across its
/// own forward) covers the dominant per-token cost with headroom, scaled by
/// the real sequence length (image tokens + caption tokens) since that is
/// what actually varies run to run - a flat allowance the way the windowed
/// engine uses one would silently under-count a large image.
pub fn int8_dit_device_bytes(cfg: &ZImageConfig, width: u32, height: u32, cap_len: u32) -> u64 {
    let dim = cfg.block_dims().dim as u64;
    let seq = image_token_count(cfg, width, height) + cap_len as u64;
    let scratch = seq * dim * 8 * 4;
    int8_cache_bytes_estimate(cfg) + scratch
}

/// Real, budget-aware DiT+encoder+VAE card placement over
/// `gpu_core::devices::{Need,Placer}` - the same seam `flux2`/`flux1`/`qwen35`
/// consume, backed by `crates/cli/src/placement.rs::BudgetPlacer`, which plans
/// against ACTUALLY MEASURED free VRAM (`residency::plan::plan`), never a bare
/// GPU count the way the superseded `default_bulk_gpu`/`encoder_on_demand`
/// pair (still used by the opt-in [`Tuning::encoder_fp32_split`] path only,
/// whose own fp32 sizing this seam does not model) did.
///
/// All three parts are declared in ONE joint call rather than `vae` following
/// a `Need::with` anchor onto `dit`/`te`: an anchor only resolves against
/// another part in the SAME `plan()` call (`residency::plan::plan`'s own
/// `index_of(anchor)` searches `parts`, nothing carried over from an earlier
/// call), and a `HotPipeline` keeps `dit`, the GPU-resident encoder tier (if
/// any) and `vae` all resident for its whole life - never staggered phases -
/// so declaring them together lets the planner see every resident byte at
/// once and naturally prefer whichever card has the most room left, which is
/// what the retired bespoke "VAE follows the encoder's now-idle card"
/// rule was approximating without ever checking real bytes.
///
/// `.apart()` on `dit`/`te` means the placer only puts them on the same card
/// when nothing else fits - exactly the signal [`Encoder::OnDemand`] exists to
/// handle (never resident together, so the ~9.5 GB encoder and the DiT never
/// compete for one card's budget at once). `vae` carries no affinity of its
/// own, so it lands wherever real remaining budget is best after `dit`/`te`
/// reserve theirs.
///
/// Returns `(dit_gpu, enc_gpu, vae_gpu)`: `enc_gpu` is `None` when the
/// encoder's own `Need` landed on `Home::Cpu` - the caller reads that the
/// same way an explicit "no GPU" choice reads today. `dit_gpu`/`vae_gpu` are
/// refused as an error if they resolve anywhere but a GPU - neither has a CPU
/// tier at these shapes, so a `Home::Cpu` there is a policy bug worth
/// surfacing loudly rather than silently misread as GPU 0.
fn place_pipeline_parts(dit_bytes: u64, enc_gpu8_bytes: u64, vae_bytes: u64, enc_gpu_explicit: Option<u32>) -> Result<(u32, Option<u32>, u32), String> {
    use gpu_core::devices::{Home, Need};
    let gpu_home = |homes: &gpu_core::devices::Homes, name: &str| match homes.of(name) {
        Some(Home::Gpu(i)) => Ok(i),
        other => Err(format!("s3dit: {name} placement produced {other:?}, expected a GPU")),
    };
    if let Some(g) = enc_gpu_explicit {
        // An explicit choice always wins outright - place dit+vae only.
        let homes = gpu_core::devices::place(&[Need::sized("dit", dit_bytes, 0).apart(), Need::sized("vae", vae_bytes, 0)])?;
        return Ok((gpu_home(&homes, "dit")?, Some(g), gpu_home(&homes, "vae")?));
    }
    let needs = [Need::sized("dit", dit_bytes, 0).apart(), Need::sized("te", enc_gpu8_bytes, 0).apart(), Need::sized("vae", vae_bytes, 0)];
    let homes = gpu_core::devices::place(&needs)?;
    let enc_gpu = match homes.of("te") {
        Some(Home::Gpu(i)) => Some(i),
        _ => None, // Cpu, or unplaced -> the CPU encoder tier
    };
    Ok((gpu_home(&homes, "dit")?, enc_gpu, gpu_home(&homes, "vae")?))
}

impl DitEngine {
    /// The fp32 build of a DiT whose adapter was folded into `weights`. A
    /// dense fold is exact at fp32; an int8 build never folds (see
    /// [`build_dit_engine`]).
    ///
    /// The folded map is an in-memory one already mutated by the fold, never
    /// written back to disk, so `Windowed` (which must reopen a real file on
    /// every miss) is not reachable from here: this still gets `Shard`
    /// unconditionally, the pre-existing (documented) 2-GPU requirement for
    /// fp32 + a LoRA adapter together.
    fn build_folded_fp32(cfg: ZImageConfig, weights: crate::block::Tensors, lh: u32, lw: u32, cap_len: u32) -> DitEngine {
        DitEngine::Shard(Box::new(ZImageDitShard::build(cfg, weights, 1, lh, lw, cap_len)))
    }

    /// The no-adapter build over a streaming `checkpoint::TensorSource` (a
    /// `crate::import::comfy_source` over a mmap'd `WeightReader`, in the
    /// production loader below) — never materializes the whole DiT
    /// checkpoint on the host. `dit_path` is only used by the `Windowed`
    /// case (hifi, fewer than 2 GPUs) to reopen the checkpoint fresh on
    /// every later `forward` call.
    fn build_from_source(hifi: bool, cfg: ZImageConfig, src: &dyn checkpoint::TensorSource, dit_path: &str, lh: u32, lw: u32, cap_len: u32, window: u32) -> DitEngine {
        if !hifi {
            return DitEngine::I8(Box::new(ZImageDitI8::build_from_source(cfg, src, 1, lh, lw, cap_len, None)));
        }
        if hifi_needs_window(gpu_core::devices::schedulable_gpu_count()) {
            let dit = ZImageDitWindowed::build_from_source(cfg.clone(), src, window, 1, lh, lw, cap_len, Some("gpu"));
            DitEngine::Windowed { dit: Box::new(dit), dit_path: dit_path.to_string(), cfg }
        } else {
            DitEngine::Shard(Box::new(ZImageDitShard::build_from_source(cfg, src, 1, lh, lw, cap_len)))
        }
    }
    fn forward(&self, latent: &[f32], cap: &[f32], t: f32) -> Vec<f32> {
        match self {
            DitEngine::I8(d) => d.forward(latent, cap, t),
            DitEngine::Shard(d) => d.forward(latent, cap, t),
            DitEngine::Windowed { dit, dit_path, cfg } => {
                let reader = open_component(dit_path).unwrap_or_else(|e| panic!("re-opening the DiT checkpoint for a windowed forward: {e}"));
                let src = crate::import::comfy_source(&reader, cfg);
                dit.forward(&src, latent, cap, t)
            }
        }
    }

    /// Observability for the churn claim: `0` for `I8`/`Shard` (nothing to
    /// stream, every block resident since build), the windowed engine's
    /// real reload count otherwise — the number that answers "is this
    /// actually reloading every block every step, or holding the pinned
    /// prefix as designed" without re-deriving it from timing.
    fn metrics(&self) -> Vec<(String, serde_json::Value)> {
        match self {
            DitEngine::I8(_) | DitEngine::Shard(_) => Vec::new(),
            DitEngine::Windowed { dit, .. } => vec![("dit_window_reloads".to_string(), serde_json::json!(dit.main_reloads()))],
        }
    }
}

/// Build the `DitEngine` for `(hifi, adapter)` on `dit_gpu` — extracted out
/// of `build_adapted` verbatim so `rebuild_dit_from_i8_cache` (the promote
/// path) can share every OTHER piece of `build_adapted` (encoder, VAE) and
/// differ on only this one, swapping it for `ZImageDitI8::rebuild_from_cache`.
/// The DiT config for a checkpoint at `dit_dir` — the ONE seam every build
/// site in this file routes through (audit F44: three sites hardcoded
/// `ZImageConfig::turbo()` independently, so per-checkpoint support would
/// have to land three times). Today it still returns the shipped Turbo
/// config unconditionally: the released Z-Image-Turbo is the only known
/// checkpoint, and its `transformer/config.json` key map has not been
/// verified in-repo, so deriving field values here would be guesswork.
/// When a second checkpoint (or the verified key map) lands, teach THIS
/// function to read `<dit_dir>/config.json`; no build site needs touching.
fn dit_config(_dit_dir: &str, tuning: &Tuning) -> ZImageConfig {
    ZImageConfig { attention: tuning.attention, ..ZImageConfig::turbo() }
}

fn build_dit_engine(paths: &Paths, spec: &BuildSpec, dit_gpu: u32, progress: &mut dyn FnMut(&str)) -> Result<DitEngine, String> {
    let BuildSpec { width, height, cap_len, hifi, adapter, tuning } = spec;
    let (cap_len, hifi, adapter) = (*cap_len, *hifi, *adapter);
    let (lh, lw) = (height / 8, width / 8);
    progress(if hifi { "building DiT (fp32, 2×GPU)" } else { "building DiT (int8, GPU)" });
    let zcfg = dit_config(&paths.dit, tuning);
    if let (Some(ap), false) = (adapter, hifi) {
        // int8: the adapter is applied beside each int8 matmul, never folded
        // into the weights (requantizing a folded weight rounds most of a
        // trained delta away). The checkpoint therefore streams exactly as in
        // the no-adapter build below; only the adapter itself is read eagerly.
        progress(&format!("loading LoRA adapter {ap}"));
        let tcfg = crate::finetune::train_cfg(&zcfg, lh, lw, cap_len);
        let lora = crate::finetune::runtime_lora(ap, &tcfg)?;
        let dreader = open_component(&paths.dit).map_err(|e| format!("open dit: {e}"))?;
        let dsrc = crate::import::comfy_source(&dreader, &zcfg);
        lora.validate(&|n| checkpoint::TensorSource::numel(&dsrc, n))?;
        gpu_core::devices::with_gpu(dit_gpu, || DitEngine::I8(Box::new(ZImageDitI8::build_from_source(zcfg.clone(), &dsrc, 1, lh, lw, cap_len, Some(&lora)))))
    } else if let Some(ap) = adapter {
        // fp32 + adapter: a dense fold is exact, but it mutates weights
        // element-wise in place, so it needs an owned, complete map
        // regardless of how the checkpoint is read. `weights` drops at the
        // end of this block, and the built engine only ever keeps its
        // 13-tensor HostWeights (see crate::dev's doc).
        let mut weights = import_comfy(read_component_tensors(&paths.dit).map_err(|e| format!("read dit: {e}"))?, &zcfg);
        progress(&format!("folding LoRA adapter {ap}"));
        let tcfg = crate::finetune::train_cfg(&zcfg, lh, lw, cap_len);
        crate::finetune::load_adapter_folded(ap, &tcfg, &mut weights)?;
        gpu_core::devices::with_gpu(dit_gpu, || DitEngine::build_folded_fp32(zcfg.clone(), weights, lh, lw, cap_len))
    } else {
        // Streaming: one tensor at a time, straight to the device (via
        // block::upload_named's chunk-bounded path). Peak host allocation
        // for the DiT's weights is then one tensor (~157 MB for
        // feed_forward.w1 once BF16 is converted), never the whole ~24 GB
        // model this replaces (import_comfy(read_component_tensors(..))
        // materializing the entire checkpoint up front).
        let dreader = open_component(&paths.dit).map_err(|e| format!("open dit: {e}"))?;
        let dsrc = crate::import::comfy_source(&dreader, &zcfg);
        gpu_core::devices::with_gpu(dit_gpu, || DitEngine::build_from_source(hifi, zcfg.clone(), &dsrc, &paths.dit, lh, lw, cap_len, tuning.window_blocks))
    }
}

/// A **resident** text-to-image pipeline: the Qwen-4B encoder (CPU), the DiT
/// (int8 on one P40, or fp32 sharded across both), and the VAE decoder are built
/// ONCE for a fixed output size and caption length, then reused across many
/// generations — no ~20 GB reload per image. Each model keeps its own device
/// handle from build time, so [`generate`](Self::generate) just runs forwards.
/// A caption shorter than `cap_len` is masked-padded out to it so the built
/// graphs stay valid (`<|endoftext|>` pad tokens, excluded as attention keys
/// past the true content length - HF attention_mask semantics); one LONGER
/// than `cap_len` is refused by name ([`fit_caption`]), never cropped to fit,
/// because conditioning on a prefix of the prompt silently produces an image
/// of a fragment of what was asked for.
/// Whether the int8 GPU encoder should be built on-demand (never resident
/// alongside the DiT) rather than resident for the pipeline's whole life.
/// True exactly when the encoder was asked to share the DiT's own card --
/// the only case where residency would make the two compete for one card's
/// budget at once (~9.5 GB encoder + ~13 GB DiT) -- and the caller hasn't
/// opted back into the old both-resident behaviour.
fn encoder_on_demand(bulk: u32, dit_gpu: u32, resident_override: bool) -> bool {
    bulk == dit_gpu && !resident_override
}

/// The encoder's GPU card, defaulted when the caller gave no explicit
/// [`Tuning::encoder_gpu`].
///
/// - **One GPU total**: no second card to choose, so CPU-by-default would
///   only be trading a smaller, on-demand int8 encoder for a larger,
///   permanently resident fp32 one - defaulting to sharing the DiT's card is
///   strictly better and is what makes memory residency automatic rather
///   than a flag the caller has to know to set.
/// - **Exactly two GPUs total**: which card is "the other one" is NOT
///   ambiguous - `gpus` minus `dit_gpu` leaves exactly one candidate - so
///   defaulting to it keeps the encode on GPU (measured "a small fraction"
///   of the CPU path's multi-minute Qwen-4B forward, see [`Encoder`]'s own
///   doc) instead of silently falling back to CPU while a second card sits
///   idle. A caller who wants that card free for something else still
///   overrides with an explicit [`Tuning::encoder_gpu`]/`--device`.
/// - **Three or more GPUs**: genuinely ambiguous (which of the N-1 remaining
///   cards), so CPU stays the conservative default.
fn default_bulk_gpu(explicit: Option<u32>, dit_gpu: u32, gpus: &[u32]) -> Option<u32> {
    explicit.or_else(|| match gpus.len() {
        1 => Some(dit_gpu),
        2 => gpus.iter().find(|&&g| g != dit_gpu).copied(),
        _ => None,
    })
}

/// Where/how the Qwen-4B text encoder runs.
enum Encoder {
    /// Whole model on the CPU (default) - no VRAM cost, but the slowest
    /// encode of the three.
    Cpu(Box<Qwen>),
    /// Whole int8 encoder on one card. The 7 per-layer linears are DP4A int8
    /// (a quarter of fp32's bytes), so the whole Qwen3-4B encoder is ~9.5 GB
    /// resident and fits a single 24 GB card alongside nothing else - leaving
    /// the DiT its own card. Encode runs on-GPU, in a small fraction of what
    /// the CPU path takes. The robust "superfast" path; the fp32
    /// [`Encoder::Split`] does not fit two P40s (non-ReBAR doubles the
    /// resident cost of every uploaded byte).
    Gpu8(Box<Qwen>),
    /// Split across two cards: `s0` (embedding + the first `cut` layers) on the
    /// mostly-empty card, `s1` (the remaining layers up to the penultimate) on the
    /// DiT's card. The fp32 encoder is ~23 GB resident — too big for one 24 GB
    /// card, but a thin tail fits alongside the 13 GB int8 DiT while the bulk sits
    /// on the spare card. Encode runs on-GPU (~1-2 s) with one small host-staged
    /// residual at the cut.
    Split { s0: Box<Qwen>, s1: Box<Qwen>, cap_len: u32 },
    /// The single-GPU case: the int8 encoder (~9.5 GB) and the int8 DiT (~13 GB)
    /// would together exceed a 24 GB card's usable budget (and comfortably
    /// exceed a unified-memory box's smaller one) if both stayed resident at
    /// once, so this variant is never resident between calls — `encode` builds
    /// it fresh from `qreader_path`, runs the one forward it needs, and drops it
    /// before returning, exactly mirroring the SDXL fix: build, use once,
    /// drop, THEN run the part that stays resident (here, the
    /// DiT sampling loop). Costs a rebuild (open + int8 quantize + upload)
    /// every `generate()` call instead of once at `build()` time - the
    /// deliberate trade for never holding both models on the card together.
    /// [`Tuning::encoder_resident`] opts back into [`Encoder::Gpu8`] on a
    /// box with enough VRAM to hold both (a 24 GB+ discrete card).
    OnDemand { qreader_path: String, qcfg: QwenConfig, cap_len: u32, gpu: u32 },
}

impl Encoder {
    /// Encode `tokens` (a right-padded `cap_len` sequence) with the pads
    /// EXCLUDED as attention keys past `content_len` — the HF
    /// `attention_mask` semantics (`Qwen::encode_padded`). An exact-length
    /// prompt (`content_len == tokens.len()`) takes the original unmasked
    /// path unchanged.
    fn encode(&self, tokens: &[u32], content_len: usize) -> Result<Vec<f32>, String> {
        let padded = content_len < tokens.len();
        match self {
            Encoder::Cpu(q) | Encoder::Gpu8(q) => Ok(if padded { q.encode_padded(tokens, content_len) } else { q.encode(tokens) }),
            Encoder::Split { s0, s1, cap_len } => {
                // Targets are unused (we read a hidden state, not a loss).
                let ign = vec![IGNORE; *cap_len as usize];
                if padded {
                    s0.arm_pad_kmask(tokens, content_len);
                    s1.arm_pad_kmask(tokens, content_len);
                }
                s0.set_batch(tokens, &ign);
                s0.run_forward(); // embed + layers 0..cut
                let boundary = s0.read_out_res(); // res[cut] (host)
                s1.write_in_res(&boundary); // res[cut] on the DiT card
                s1.run_forward(); // layers cut..n_layers-1
                let out = s1.read_out_res(); // res[n_layers-1] == penultimate hidden (== Qwen::encode)
                if padded {
                    s0.disarm_kmask();
                    s1.disarm_kmask();
                }
                Ok(out)
            }
            Encoder::OnDemand { qreader_path, qcfg, cap_len, gpu } => {
                let reader = open_component(qreader_path).map_err(|e| format!("open qwen: {e}"))?;
                let src = qwen3::import::hf_source(&reader, qcfg)?;
                let n = qcfg.n_layers as usize;
                let cap = gpu_core::devices::with_gpu(*gpu, || {
                    let e = Qwen::new_shard_i8(qcfg.clone(), 1, *cap_len, &src, Shard { start: 0, end: n - 1, embed: true, head: false, gpu_index: *gpu as usize });
                    if padded { e.encode_padded(tokens, content_len) } else { e.encode(tokens) }
                    // `e` drops here -- the encoder never outlives this call.
                })?;
                Ok(cap)
            }
        }
    }
}

pub struct HotPipeline {
    tok: QwenBpe,
    enc: Encoder,
    dit: DitEngine,
    vae: VaeDecoder,
    cap_len: u32,
    lh: u32,
    lw: u32,
    width: u32,
    height: u32,
    hifi: bool,
}

impl HotPipeline {
    pub fn cap_len(&self) -> u32 {
        self.cap_len
    }
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
    pub fn hifi(&self) -> bool {
        self.hifi
    }

    /// Model-specific observability (`Instance::metrics`'s contract) — the
    /// weight-window's reload count when the DiT is streaming
    /// ([`DitEngine::Windowed`]), nothing otherwise.
    pub fn metrics(&self) -> Vec<(String, serde_json::Value)> {
        self.dit.metrics()
    }

    /// Build the resident models `spec` names: its `width×height`, `cap_len`
    /// caption tokens, precision, optional saved LoRA adapter (applied beside the
    /// int8 matmuls, or folded into the weights of an fp32 engine, so the
    /// resident pipeline generates adapter-conditioned images with no other
    /// change) and
    /// [`Tuning`]. This is the slow one-time step (~weights load + int8
    /// quantise / shard build); `generate` afterwards is fast. `progress(msg)`
    /// streams the build stages.
    pub fn build_adapted(paths: &Paths, spec: &BuildSpec, mut progress: impl FnMut(&str)) -> Result<HotPipeline, String> {
        let BuildSpec { width, height, cap_len, hifi, tuning, .. } = spec;
        let (width, height, cap_len, hifi) = (*width, *height, *cap_len, *hifi);
        check_build_shape(&paths.dit, width, height, cap_len)?;
        let (lh, lw) = (height / 8, width / 8);

        progress("loading tokenizer");
        let tok = QwenBpe::from_file(&paths.tokenizer)?;

        // Where the Qwen-4B encoder runs. `tuning.encoder_gpu = i` (when NOT
        // hifi — hifi already uses both cards for the DiT) shards it across two
        // cards: the bulk (embedding + first ~¾ of the layers) on GPU `i` (the
        // otherwise-empty card) and the thin tail on the DiT's card. The whole fp32
        // encoder (~23 GB resident) does not fit one 24 GB card, but this split
        // does, and the encode then runs on-GPU (~1-2 s) instead of ~38 s on the
        // CPU. Unset ⇒ CPU. Card-agnostic: you choose the bulk-card index.
        let qcfg = QwenConfig::qwen3_4b();
        // Streaming: `qreader` mmaps the checkpoint's header only, and `qsrc`
        // resolves brain's parameter names against it with no tensor bytes
        // read yet -- `Qwen::new_shard{,_i8}` below pull one tensor at a time
        // straight to the device. This replaces the old
        // read_component_tensors -> brain_init_from_hf pair, which built two
        // full ~16 GB host copies of the Qwen3-4B encoder (the file read, then
        // the renamed map) before a single device byte was ever allocated.
        let qreader = open_component(&paths.qwen).map_err(|e| format!("open qwen: {e}"))?;
        let qsrc = qwen3::import::hf_source(&qreader, &qcfg)?;
        // All placement below goes through the device registry (explicit Shard
        // indices / scoped `with_gpu`).
        let enc_gpu_explicit = tuning.encoder_gpu;
        // dit/encoder/VAE card placement. `tuning.encoder_fp32_split` keeps
        // its own index-based math untouched below (its ~16 GB fp32 sizing is
        // not what `place_pipeline_parts`'s int8-shaped `Need`s model); every
        // other path goes through the real, budget-aware seam.
        let fp32split = !hifi && tuning.encoder_fp32_split;
        let (dit_gpu, enc_gpu, vae_gpu): (u32, Option<u32>, u32) = if fp32split {
            let dit_gpu = gpu_core::devices::current_gpu().unwrap_or(0);
            let enc_gpu = default_bulk_gpu(enc_gpu_explicit, dit_gpu, &gpu_core::devices::ambient_compute_set().gpus);
            (dit_gpu, enc_gpu, dit_gpu)
        } else {
            let dit_cfg = dit_config(&paths.dit, tuning);
            let dit_bytes = if hifi {
                hifi_cost_bytes(gpu_core::devices::ambient_compute_set().gpus.len(), tuning.window_blocks).0
            } else {
                int8_dit_device_bytes(&dit_cfg, width, height, cap_len)
            };
            let vae_bytes = vae::decoder_device_bytes_for_pixels(&zimage_vae_config(), width as u64 * height as u64);
            place_pipeline_parts(dit_bytes, ENCODER_GPU8_BYTES, vae_bytes, enc_gpu_explicit)?
        };

        // For the 2-card encoder split we interleave the builds: bulk shard on the
        // empty GPU `bulk`, THEN the DiT on GPU `dit_gpu` (while that card is still
        // empty, so the DiT's transient upload-staging spike has headroom), THEN the
        // thin tail shard packed on top of the DiT. Building the tail last is what
        // makes GPU `dit_gpu` fit — the DiT's peak staging never overlaps the tail's
        // resident bytes. `split` carries the params needed to finish after the DiT.
        let mut split: Option<(Qwen, usize, usize, u32)> = None; // (s0, cut, n, di)
        let enc_cpu = match (enc_gpu, hifi) {
            (Some(bulk), false) if fp32split => {
                let n = qcfg.n_layers as usize;
                // fp32 2-card split (opt-in; needs a large-binding / ReBAR card — it
                // does NOT fit two P40s). Cut point: layers 0..cut (+ embedding) on
                // the bulk card, cut..n-1 on the DiT's card. The fp32 encoder is
                // ~16 GB and each card's usable budget (weights × ~2 alloc overhead
                // on non-ReBAR Pascal) is < 24 GB, so the bulk must NOT exceed ~11 GB
                // (≈ embed + ⅔ of the layers). `tuning.encoder_cut` overrides.
                let cut = tuning.encoder_cut.map_or((n * 2) / 3, |c| c as usize).min(n - 1);
                progress(&format!("building Qwen-4B encoder bulk (fp32 split @{cut}: GPU {bulk} + GPU {dit_gpu})"));
                // Bulk shard: embedding + layers 0..cut on the (empty) bulk card.
                let s0 = Qwen::new_shard(qcfg.clone(), 1, cap_len, &qsrc, false, Shard { start: 0, end: cut, embed: true, head: false, gpu_index: bulk as usize });
                split = Some((s0, cut, n, dit_gpu));
                None // tail (and thus Encoder::Split) assembled after the DiT below
            }
            (Some(bulk), false) if encoder_on_demand(bulk, dit_gpu, tuning.encoder_resident) => {
                // Same card as the DiT: the int8 encoder (~9.5 GB) and the
                // int8 DiT (~13 GB) together would exceed most single cards'
                // usable budget (and comfortably exceed a unified-memory
                // box's), so neither is built here -- `Encoder::OnDemand`
                // builds, encodes, and drops the encoder inside every
                // `generate()` call instead, so it and the DiT are never
                // resident at once. Opt back into the
                // old both-resident behaviour with
                // `tuning.encoder_resident` on a card with room for
                // both (a real 24 GB+ discrete GPU).
                progress(&format!("using on-demand Qwen-4B encoder (int8 DP4A, GPU {bulk} shared with the DiT)"));
                Some(Encoder::OnDemand { qreader_path: paths.qwen.clone(), qcfg: qcfg.clone(), cap_len, gpu: bulk })
            }
            (Some(bulk), false) => {
                // A genuinely separate card from the DiT's (or
                // `tuning.encoder_resident` opting back in): whole
                // Qwen-4B in int8 (DP4A), built once, resident for the
                // pipeline's whole life. ~9.5 GB resident. `end: n-1` skips
                // the unused last layer (encode reads the penultimate hidden).
                let n = qcfg.n_layers as usize;
                progress(&format!("building Qwen-4B encoder (int8 DP4A, GPU {bulk})"));
                let e = Qwen::new_shard_i8(qcfg.clone(), 1, cap_len, &qsrc, Shard { start: 0, end: n - 1, embed: true, head: false, gpu_index: bulk as usize });
                Some(Encoder::Gpu8(Box::new(e)))
            }
            _ => {
                progress("building Qwen-4B encoder (CPU/AVX2)");
                let e = gpu_core::devices::with_host_tier(|| Qwen::new_shard(qcfg.clone(), 1, cap_len, &qsrc, false, Shard::whole(qcfg.n_layers as usize)));
                Some(Encoder::Cpu(Box::new(e)))
            }
        };

        let dit = build_dit_engine(paths, spec, dit_gpu, &mut progress)?;

        // Now the DiT is resident and its staging is reclaimed — pack the thin
        // encoder tail on top of it (GPU `dit_gpu`), then assemble Encoder::Split.
        let enc = match (enc_cpu, split) {
            (Some(e), _) => e,
            (None, Some((s0, cut, n, di))) => {
                progress(&format!("building Qwen-4B encoder tail (layers {cut}..{})", n - 1));
                let s1 = Qwen::new_shard(qcfg.clone(), 1, cap_len, &qsrc, false, Shard { start: cut, end: n - 1, embed: false, head: false, gpu_index: di as usize });
                Encoder::Split { s0: Box::new(s0), s1: Box::new(s1), cap_len }
            }
            (None, None) => unreachable!("encoder neither CPU nor split"),
        };
        drop(qsrc);
        drop(qreader);

        // VAE placement: `vae_gpu` already came out of the same joint
        // `place_pipeline_parts` call as `dit_gpu`/`enc_gpu` above (or, on the
        // fp32-split path, is pinned to `dit_gpu` - unchanged from before),
        // so it already accounts for real remaining budget on every card
        // rather than a scripted "follow the encoder's idle card" rule.
        progress(&format!("building VAE decoder (GPU {vae_gpu})"));
        // `VaeDecoder::from_diffusers`'s `Some("cpu")`/`Some("gpu")` already pick
        // the device explicitly regardless of the ambient default backend, so no
        // scope is needed here (unlike the CPU encoder above, whose
        // `Qwen::new_shard` has no such explicit-device parameter).
        let vtensors = tensors_map(read_component_tensors(&paths.vae).map_err(|e| format!("read vae: {e}"))?);
        let vae = gpu_core::devices::with_gpu(vae_gpu, || {
            VaeDecoder::from_diffusers(zimage_vae_config(), &vtensors, lh, lw, Some("gpu"))
        })?;

        Ok(HotPipeline { tok, enc, dit, vae, cap_len, lh, lw, width, height, hifi })
    }

    /// The plain-int8 (no adapter, no hifi) tokenizer+encoder+VAE assembly,
    /// shared by [`Self::build_adapted_with_cache`] and
    /// [`Self::build_from_dit_cache`] — the two demote/promote entry
    /// points — so neither re-derives the (already load-bearing, tested
    /// via `build_adapted`) encoder-selection logic independently.
    /// `build_dit` receives `(dit_gpu, lh, lw)` and must build+place the
    /// DiT on `dit_gpu` itself; this function does not touch it beyond
    /// that. Left OUT of `build_adapted` itself deliberately: that
    /// function's adapter/hifi generality needs its own, unmodified path,
    /// never sharing code with a promote-only feature.
    fn assemble_int8_pipeline(paths: &Paths, spec: &BuildSpec, build_dit: impl FnOnce(u32, u32, u32) -> Result<DitEngine, String>, mut progress: impl FnMut(&str)) -> Result<HotPipeline, String> {
        let BuildSpec { width, height, cap_len, tuning, .. } = spec;
        let (width, height, cap_len) = (*width, *height, *cap_len);
        check_build_shape(&paths.dit, width, height, cap_len)?;
        let (lh, lw) = (height / 8, width / 8);

        progress("loading tokenizer");
        let tok = QwenBpe::from_file(&paths.tokenizer)?;

        let qcfg = QwenConfig::qwen3_4b();
        let qreader = open_component(&paths.qwen).map_err(|e| format!("open qwen: {e}"))?;
        let qsrc = qwen3::import::hf_source(&qreader, &qcfg)?;
        let dit_bytes = int8_dit_device_bytes(&dit_config(&paths.dit, tuning), width, height, cap_len);
        let vae_bytes = vae::decoder_device_bytes_for_pixels(&zimage_vae_config(), width as u64 * height as u64);
        let (dit_gpu, enc_gpu, vae_gpu) = place_pipeline_parts(dit_bytes, ENCODER_GPU8_BYTES, vae_bytes, tuning.encoder_gpu)?;

        // Same three arms as build_adapted's !hifi cases (no fp32-split arm
        // -- that one only ever applies when hifi, which these entry points
        // never are).
        let enc = match enc_gpu {
            Some(bulk) if encoder_on_demand(bulk, dit_gpu, tuning.encoder_resident) => {
                progress(&format!("using on-demand Qwen-4B encoder (int8 DP4A, GPU {bulk} shared with the DiT)"));
                Encoder::OnDemand { qreader_path: paths.qwen.clone(), qcfg: qcfg.clone(), cap_len, gpu: bulk }
            }
            Some(bulk) => {
                let n = qcfg.n_layers as usize;
                progress(&format!("building Qwen-4B encoder (int8 DP4A, GPU {bulk})"));
                let e = Qwen::new_shard_i8(qcfg.clone(), 1, cap_len, &qsrc, Shard { start: 0, end: n - 1, embed: true, head: false, gpu_index: bulk as usize });
                Encoder::Gpu8(Box::new(e))
            }
            None => {
                progress("building Qwen-4B encoder (CPU/AVX2)");
                let e = gpu_core::devices::with_host_tier(|| Qwen::new_shard(qcfg.clone(), 1, cap_len, &qsrc, false, Shard::whole(qcfg.n_layers as usize)));
                Encoder::Cpu(Box::new(e))
            }
        };
        drop(qsrc);
        drop(qreader);

        let dit = build_dit(dit_gpu, lh, lw)?;

        progress(&format!("building VAE decoder (GPU {vae_gpu})"));
        let vtensors = tensors_map(read_component_tensors(&paths.vae).map_err(|e| format!("read vae: {e}"))?);
        let vae = gpu_core::devices::with_gpu(vae_gpu, || VaeDecoder::from_diffusers(zimage_vae_config(), &vtensors, lh, lw, Some("gpu")))?;

        Ok(HotPipeline { tok, enc, dit, vae, cap_len, lh, lw, width, height, hifi: false })
    }

    /// Like [`Self::build`] (plain int8, no adapter), but ALSO returns a
    /// [`crate::DitI8Cache`] snapshot of the DiT's already-quantized host
    /// weights — the demote-preparing build. Costs real, permanent host
    /// RAM for as long as the cache lives (see
    /// `ZImageDitI8::build_from_source_with_cache`'s doc); an explicit
    /// choice by the caller (`crates/serving/src/executor.rs`'s
    /// `ZImageInstance`), never the default [`Self::build_adapted`] path.
    pub fn build_adapted_with_cache(paths: &Paths, spec: &BuildSpec, progress: impl FnMut(&str)) -> Result<(HotPipeline, crate::DitI8Cache), String> {
        if spec.hifi || spec.adapter.is_some() {
            return Err("s3dit: a demote cache exists only for a plain int8 build (no fp32, no adapter)".to_string());
        }
        let cap_len = spec.cap_len;
        let paths = paths.clone();
        let cache_slot: std::rc::Rc<std::cell::RefCell<Option<crate::DitI8Cache>>> = Default::default();
        let slot = cache_slot.clone();
        let dit_paths = paths.clone();
        let tuning = spec.tuning.clone();
        let pipe = Self::assemble_int8_pipeline(
            &paths,
            spec,
            move |dit_gpu, lh, lw| {
                let zcfg = dit_config(&dit_paths.dit, &tuning);
                let dreader = open_component(&dit_paths.dit).map_err(|e| format!("open dit: {e}"))?;
                let dsrc = crate::import::comfy_source(&dreader, &zcfg);
                let (dit, cache) = gpu_core::devices::with_gpu(dit_gpu, || crate::ZImageDitI8::build_from_source_with_cache(zcfg, &dsrc, 1, lh, lw, cap_len))?;
                *slot.borrow_mut() = Some(cache);
                Ok(DitEngine::I8(Box::new(dit)))
            },
            progress,
        )?;
        let cache = cache_slot.borrow_mut().take().expect("assemble_int8_pipeline only returns Ok after build_dit ran and set this");
        Ok((pipe, cache))
    }

    /// [`Self::build_adapted_with_cache`]'s promote sibling: rebuild the
    /// int8 pipeline WITHOUT touching the DiT checkpoint at all, using
    /// `cache` instead. `crates/serving/src/executor.rs`'s
    /// `ZImageInstance::promote` is the caller.
    pub fn build_from_dit_cache(paths: &Paths, spec: &BuildSpec, cache: &crate::DitI8Cache, progress: impl FnMut(&str)) -> Result<HotPipeline, String> {
        let cap_len = spec.cap_len;
        Self::assemble_int8_pipeline(
            paths,
            spec,
            |dit_gpu, lh, lw| Ok(DitEngine::I8(Box::new(gpu_core::devices::with_gpu(dit_gpu, || crate::ZImageDitI8::rebuild_from_cache(cache, 1, lh, lw, cap_len))?))),
            progress,
        )
    }

    /// Tokenize `prompt`, masked-pad it to `cap_len` - or REFUSE it when it is
    /// longer than the capacity this pipeline was built for, never crop it -
    /// and run encode → DiT sampling → VAE decode on the resident models.
    /// Fast (no weight loads).
    /// `cancel` is polled between sampling steps: a cancelled token aborts with
    /// `Err("cancelled")` (pass an unarmed `Default` token to run uninterrupted).
    pub fn generate(&self, prompt: &str, seed: u64, steps: u32, cancel: &capability::CancelToken, mut progress: impl FnMut(u32, u32, &str)) -> Result<Image, String> {
        let steps = steps.max(1);
        check_steps(steps)?;
        let total = steps + 2;

        // 1. tokenize, then fit to the built capacity -- masked-padded when it
        // fits, REFUSED when it does not (see `fit_caption`: conditioning on a
        // prefix of the user's prompt behind a warning is not an option).
        // Masked-pad, like flux2's encoder path: a dedicated PAD token,
        // excluded as an attention KEY past the true content length (HF
        // attention_mask semantics). The old scheme repeated the LAST token
        // with no mask, so the caption features -- all cap_len rows of which
        // the S3-DiT attends unmasked -- depended on how many copies of the
        // final token the encoder saw (the unsoundness class the LFM ledger
        // documents; audit F17).
        progress(1, total, "encoding prompt (Qwen-4B, CPU)");
        let templated = self.tok.apply_chat_template(&[("user", prompt)], true);
        let (tokens, content) = fit_caption(self.tok.encode(&templated), self.cap_len as usize)?;
        let cap = self.enc.encode(&tokens, content)?; // [cap_len · 2560]

        // 2. seeded latent + scheduler.
        let n = (16 * self.lh * self.lw) as usize;
        let mut lat = randn(n, seed);
        let seq_len = ((self.lh / 2) * (self.lw / 2)) as usize;
        let sigmas = dynamic_shift(&default_z_image_sigmas(steps as usize), calc_mu(seq_len));
        let mut sched = FlowMatchEulerScheduler::new(FlowMatchConfig { num_train_timesteps: 1000, shift: 1.0, invert_sigmas: false });
        sched.set_timesteps(&sigmas);
        let ts = sched.timesteps().to_vec();
        let sig_full = sched.sigmas().to_vec();

        // 3. flow-match sampling on the resident DiT.
        for i in 0..steps as usize {
            cancel.check()?;
            progress(2 + i as u32, total, if self.hifi { "sampling (fp32, 2×GPU)" } else { "sampling" });
            let t_dit = (1000.0 - ts[i]) / 1000.0;
            let v: Vec<f32> = self.dit.forward(&lat, &cap, t_dit).iter().map(|&x| -x).collect();
            let dt = sig_full[i + 1] - sig_full[i];
            for (x, &vv) in lat.iter_mut().zip(&v) {
                *x += dt * vv;
            }
        }

        // 4. VAE decode + postprocess.
        progress(total, total, "decoding (VAE)");
        let dec_in: Vec<f32> = lat.iter().map(|&x| x / VAE_SCALE + VAE_SHIFT).collect();
        let chw = self.vae.decode(&dec_in);
        let (h, w) = (self.height as usize, self.width as usize);
        let hwc = imaging::pixels::chw_signed_to_hwc_unit(&chw, 3, h, w);
        Ok(Image { hwc, w, h })
    }
}

/// A generated image: interleaved-RGB HWC in `[0,1]`.
pub struct Image {
    pub hwc: Vec<f32>,
    pub w: usize,
    pub h: usize,
}

/// An input image (+ optional mask) to condition generation on — the shared
/// substrate of image2image, inpaint and outpaint. The image is VAE-encoded to a
/// latent, partially re-noised (per `strength`), and denoised the rest of the way.
pub struct Init<'a> {
    /// Source image, HWC interleaved RGB in `[0,1]`, size `opts.width×opts.height`.
    pub image: &'a [f32],
    /// `0` = keep the input unchanged, `1` = ignore it (full re-generation). Sets
    /// how far back into the noise schedule sampling starts.
    pub strength: f32,
    /// Optional inpaint mask, `height·width` single-channel in `[0,1]` (`1` =
    /// regenerate, `0` = keep). When present, kept regions are re-anchored to the
    /// (noised) input at every step so only the masked area changes.
    pub mask: Option<&'a [f32]>,
    /// Feather radius in **latent cells** (the VAE downscales by 8). `0` = a hard mask
    /// edge; larger blurs the mask boundary so the regenerated region blends
    /// smoothly into the kept pixels instead of showing a seam.
    pub feather: u32,
    /// Outpaint: when set, `image` is the UN-padded source (`src_w x src_h`)
    /// and `mask` must be `None`; the pipeline builds the edge-replicated canvas
    /// (`opts.width x opts.height`, which must equal [`outpaint_size`]) and the
    /// keep/regenerate mask itself, on the VAE's device.
    pub outpaint: Option<Outpaint>,
}

/// The source extent and added border of an outpaint; see [`Init::outpaint`].
#[derive(Clone, Copy, Debug)]
pub struct Outpaint {
    pub src_w: usize,
    pub src_h: usize,
    pub border: imaging::device::Border,
}

/// Deterministic standard-normal samples via xorshift64* + paired uniform-to-normal transform - a fixed
/// seed always yields the same latent (so generation is reproducible).
fn randn(n: usize, seed: u64) -> Vec<f32> {
    model::hostmath::randn(n, seed)
}

/// diffusers `calculate_shift` for Z-Image (base_seq 256, max 4096, shifts 0.5..1.15).
fn calc_mu(seq_len: usize) -> f32 {
    let m = (1.15 - 0.5) / (4096.0 - 256.0);
    0.5 + m * (seq_len as f32 - 256.0)
}

/// diffusers exponential time-shift: `σ' = e^mu / (e^mu + 1/σ − 1)`.
fn dynamic_shift(sigmas: &[f32], mu: f32) -> Vec<f32> {
    let e = mu.exp();
    sigmas.iter().map(|&s| e / (e + 1.0 / s - 1.0)).collect()
}

pub(crate) fn tensors_map(v: Vec<checkpoint::safetensors::StTensor>) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
    v.into_iter().map(|t| (t.name, (t.shape, t.data))).collect()
}

/// The FLUX-style 16-channel VAE config Z-Image ships (weights/vae/config.json).
pub(crate) fn zimage_vae_config() -> VaeConfig {
    VaeConfig {
        in_channels: 3,
        out_channels: 3,
        latent_channels: 16,
        block_out_channels: vec![128, 256, 512, 512],
        layers_per_block: 2,
        norm_num_groups: 32,
        norm_eps: 1e-6,
        mid_block_add_attention: true,
        scaling_factor: 0.3611,
        shift_factor: 0.1159,
        use_quant_conv: false,
        use_post_quant_conv: false,
        patch_size: [1, 1],
        batch_norm_eps: 1e-4,
    }
}

/// VAE scale/shift → DiT latent space. Decode is `z/scale + shift`; encode is the
/// inverse `(z − shift)·scale`. (Z-Image VAE: scale 0.3611, shift 0.1159.)
const VAE_SCALE: f32 = 0.3611;
const VAE_SHIFT: f32 = 0.1159;

/// Canvas size of an outpaint: the source plus `border`, each total rounded up
/// to a multiple of 16 (VAE/patch constraint), the extra falling on the
/// right/bottom. Refuses an overflowing or device-unaddressable canvas.
pub fn outpaint_size(w: usize, h: usize, border: imaging::device::Border) -> Result<(usize, usize), String> {
    let total = |n: usize, lo: u32, hi: u32| n.checked_add(lo as usize).and_then(|v| v.checked_add(hi as usize)).map(|v| v.next_multiple_of(16));
    let (nw, nh) = total(w, border.left, border.right).zip(total(h, border.top, border.bottom)).ok_or("outpaint: borders overflow")?;
    if nw.checked_mul(nh).and_then(|n| n.checked_mul(3)).is_none_or(|n| n > u32::MAX as usize) {
        return Err(format!("outpaint: a {nw}x{nh} canvas exceeds the device's addressable range"));
    }
    Ok((nw, nh))
}

/// Assemble an outpaint canvas: the input placed with `border` px added
/// (edge-replicated so the VAE encode sees plausible content), padded to
/// [`outpaint_size`]. Returns the canvas (HWC `[0,1]`), a mask (`1` = new
/// border to regenerate, `0` = keep the original), and the canvas `nw,nh`.
///
/// Two [`imaging::Ctx::pad`] dispatches on `ctx`: the image with
/// [`imaging::device::Fill::Edge`], and an all-zero plane with
/// `Fill::Constant(1.0)` for the mask. The image crosses the device as NLC
/// (`to_chw` / `to_hwc`), so the host does no per-pixel work.
fn build_outpaint_canvas(
    ctx: &imaging::Ctx,
    img: &[f32],
    w: usize,
    h: usize,
    border: imaging::device::Border,
) -> Result<(Vec<f32>, Vec<f32>, usize, usize), String> {
    use imaging::device::{Border, Fill};
    if img.len() != w * h * 3 {
        return Err(format!("outpaint: image is {} floats, expected {} (HWC {w}x{h}x3)", img.len(), w * h * 3));
    }
    let (nw, nh) = outpaint_size(w, h, border)?;
    // `outpaint_size` bounded every extent below `u32::MAX`.
    let dim = |n: usize| n as u32;
    let full = Border { right: dim(nw - w) - border.left, bottom: dim(nh - h) - border.top, ..border };
    let rgb = imaging::Shape::new(1, 3, dim(h), dim(w));
    let plane = imaging::Shape::new(1, 1, rgb.h, rgb.w);

    let chw = ctx.to_chw(&ctx.upload("s3dit.outpaint.image", img), rgb);
    let (canvas, canvas_shape) = ctx.pad(&chw, rgb, full, Fill::Edge);
    let canvas = ctx.download(&ctx.to_hwc(&canvas, canvas_shape), canvas_shape.numel());

    let keep = ctx.upload("s3dit.outpaint.keep", &vec![0f32; plane.numel() as usize]);
    let (mask, mask_shape) = ctx.pad(&keep, plane, full, Fill::Constant(1.0));
    let mask = ctx.download(&mask, mask_shape.numel());
    Ok((canvas, mask, nw, nh))
}

/// The inpaint mask at latent resolution: the full-res `[h·w]` mask
/// area-averaged down to `[lh·lw]` (the VAE downscales by 8), keeping soft
/// values in `[0,1]`, then feathered by `radius` latent cells each side so the
/// hard edge becomes a ramp the inpaint/outpaint boundary blends across.
///
/// The ramp is border-clamped ([`imaging::mask::FeatherEdge::Replicate`]): a
/// zero border would fade the mask towards the image edge, which is not what
/// "regenerate this region" means there. `radius = 0` skips the blur.
fn latent_mask(ctx: &imaging::Ctx, mask: &[f32], w: usize, h: usize, lw: usize, lh: usize, radius: u32) -> Result<Vec<f32>, String> {
    if mask.len() != w * h {
        return Err(format!("mask is {} floats, expected {} ({w}x{h})", mask.len(), w * h));
    }
    let dim = |n: usize| u32::try_from(n).map_err(|_| format!("{n} does not fit a device dimension"));
    let s = imaging::Shape::new(1, 1, dim(h)?, dim(w)?);
    let (ds, ds_shape) = imaging::mask::downsample(ctx, &ctx.upload("s3dit.mask", mask), s, dim(lh)?, dim(lw)?);
    let out = imaging::mask::feather(ctx, &ds, ds_shape, radius, imaging::mask::FeatherEdge::Replicate);
    Ok(ctx.download(&out, ds_shape.numel()))
}

/// Generate an image from `prompt` (text-to-image). `progress(step, total, msg)`
/// streams updates. `cancel` is checked on entry and polled once per sampling
/// step; a fired token ends the run with `Err("cancelled")`.
pub fn generate(prompt: &str, opts: &Opts, paths: &Paths, cancel: &capability::CancelToken, progress: impl FnMut(u32, u32, &str)) -> Result<Image, String> {
    generate_core(prompt, opts, paths, None, cancel, progress)
}

/// Image-to-image / inpaint / outpaint: regenerate `init.image` toward `prompt`.
/// A mask (`init.mask`) restricts changes to the masked region (inpaint/outpaint).
/// `cancel` is checked on entry and polled once per sampling step; a fired
/// token ends the run with `Err("cancelled")`.
pub fn generate_img(prompt: &str, opts: &Opts, paths: &Paths, init: Init, cancel: &capability::CancelToken, progress: impl FnMut(u32, u32, &str)) -> Result<Image, String> {
    generate_core(prompt, opts, paths, Some(init), cancel, progress)
}

/// Shared pipeline for all four actions. With `init = None` it starts from pure
/// noise (text2image); with an init image it VAE-encodes it, re-noises to the
/// `strength`-determined step, and (for inpaint) re-anchors the kept region each
/// step.
fn generate_core(prompt: &str, opts: &Opts, paths: &Paths, init: Option<Init>, cancel: &capability::CancelToken, mut progress: impl FnMut(u32, u32, &str)) -> Result<Image, String> {
    cancel.check()?;
    let total = opts.steps + 2; // encode + N sampling + decode
    let zcfg = dit_config(&paths.dit, &opts.tuning);
    check_image_size(&zcfg, opts.width, opts.height)?;
    let (lh, lw) = (opts.height / 8, opts.width / 8); // VAE downscale 8

    // 1. tokenize (chat template) --------------------------------------------
    let tok = QwenBpe::from_file(&paths.tokenizer)?;
    let templated = tok.apply_chat_template(&[("user", prompt)], true);
    let tokens = tok.encode(&templated);
    // These actions build the DiT per call, so the caption length IS the
    // prompt's own -- nothing is padded and nothing is truncated. It still has
    // to be a length the DiT's RoPE table can address.
    let cap_len = tokens.len() as u32;
    check_cap_len(&zcfg, cap_len, 1)?;

    // 2. Qwen-4B encode → caption features (penultimate hidden). Dropped after. -
    //
    // The encoder is a SINGLE forward pass (not the heavy iterative compute), and
    // its ~16.8 GB of f32 weights plus Vulkan's upload staging bump a 24 GB P40's
    // ceiling. So we run just this one-shot on the CPU (AVX2+FMA matmul, a few
    // seconds) and keep the *heavy* work — the 8-step DiT and the VAE — on the GPU
    // (VRAM), which is where the repeated compute belongs. This is the intended
    // "CPU only as a fallback for the piece that doesn't fit" split.
    progress(1, total, "encoding prompt (Qwen-4B, CPU/AVX2)");
    let qcfg = QwenConfig::qwen3_4b();
    // Streaming: peak host allocation for the encoder is one tensor, not the
    // whole ~16 GB model (see `build_adapted`'s identical fix, above).
    let qreader = open_component(&paths.qwen).map_err(|e| format!("open qwen: {e}"))?;
    let qsrc = qwen3::import::hf_source(&qreader, &qcfg)?;
    let cap = {
        // The encoder builds on the CPU (AVX2); the heavy compute after it stays on the ambient device.
        let enc = gpu_core::devices::with_host_tier(|| Qwen::new_shard(qcfg.clone(), 1, cap_len, &qsrc, false, qwen3::Shard::whole(qcfg.n_layers as usize)));
        enc.encode(&tokens) // [cap_len · 2560]
    };
    drop(qsrc);
    drop(qreader);

    // 3. scheduler (dynamic-shifted sigmas; brain applies shift=1 so we pre-shift).
    // `sig_full` is the N+1 sigmas (N shifted step sigmas + terminal 0).
    let seq_len = ((lh / 2) * (lw / 2)) as usize; // DiT patch 2
    let sigmas = dynamic_shift(&default_z_image_sigmas(opts.steps as usize), calc_mu(seq_len));
    let mut sched = FlowMatchEulerScheduler::new(FlowMatchConfig { num_train_timesteps: 1000, shift: 1.0, invert_sigmas: false });
    sched.set_timesteps(&sigmas);
    let ts = sched.timesteps().to_vec();
    let sig_full = sched.sigmas().to_vec();

    // 4. starting latent -----------------------------------------------------
    // Fixed seeded noise. text2image starts from it directly (σ≈1). An init image
    // is VAE-encoded to a latent `lat0`, then re-noised to the strength-chosen
    // step: `x = (1−σ)·lat0 + σ·noise` (flow-matching forward). A mask + `lat0`
    // are kept for per-step re-anchoring of the un-masked region (inpaint).
    let n = (16 * lh * lw) as usize;
    let noise = randn(n, opts.seed);
    let plane = (lh * lw) as usize;
    let (mut lat, start_step, mask_lat, lat0): LatentInit = match &init {
        None => (noise.clone(), 0, None, None),
        Some(init) => {
            progress(1, total, "encoding image (VAE)");
            let (h, w) = (opts.height as usize, opts.width as usize);
            let vtensors = tensors_map(read_component_tensors(&paths.vae).map_err(|e| format!("read vae: {e}"))?);
            let enc = VaeEncoder::from_diffusers(zimage_vae_config(), &vtensors, opts.height, opts.width, Some("gpu"));
            // The imaging kernels share the encoder's device: one device per process.
            let imaging_gpu = enc.gpu().new_like(imaging::PIPELINES);
            let ictx = imaging::Ctx::new(&imaging_gpu);
            let (image, mask): (std::borrow::Cow<[f32]>, Option<std::borrow::Cow<[f32]>>) = match init.outpaint {
                Some(o) => {
                    if init.mask.is_some() {
                        return Err("outpaint builds its own mask; Init::mask must be None".into());
                    }
                    let (canvas, mask, nw, nh) = build_outpaint_canvas(&ictx, init.image, o.src_w, o.src_h, o.border)?;
                    if (nw, nh) != (w, h) {
                        return Err(format!("outpaint canvas is {nw}x{nh} but the options say {w}x{h}"));
                    }
                    (canvas.into(), Some(mask.into()))
                }
                None => (init.image.into(), init.mask.map(Into::into)),
            };
            if image.len() != 3 * h * w {
                return Err(format!("init image is {} floats, expected {} (HWC {w}×{h}×3)", image.len(), 3 * h * w));
            }
            // HWC [0,1] → CHW [-1,1] (VAE-native).
            let chw_in = imaging::pixels::hwc_unit_to_chw_signed(&image, 3, h, w);
            let mean = enc.encode_mean(&chw_in, lh, lw);
            let lat0: Vec<f32> = mean.iter().map(|&z| (z - VAE_SHIFT) * VAE_SCALE).collect();

            let strength = init.strength.clamp(0.0, 1.0);
            let init_t = ((opts.steps as f32 * strength).round() as usize).min(opts.steps as usize);
            let start = (opts.steps as usize).saturating_sub(init_t);
            let sig = sig_full[start];

            let mask_lat = mask.map(|m| latent_mask(&ictx, &m, w, h, lw as usize, lh as usize, init.feather)).transpose()?;
            drop(imaging_gpu);
            drop(enc);

            // The masked (`mask=1`, "regenerate") region starts from PURE noise,
            // not the strength-blended `(1-sigma)*lat0 + sigma*noise` used for
            // image2image: that blend leaves a `(1-sigma)` sliver of the ORIGINAL
            // latent under the mask - small in magnitude at the default
            // strength 0.85, but STRUCTURED rather than random, which a
            // diffusion model latches onto far more readily than noise of the
            // same magnitude, pulling the "regenerated" region back toward the
            // original content instead of the prompt. `mask=1` means "ignore the
            // original here", so its starting point must not carry any of it.
            // The kept (`mask=0`) region still uses the strength blend, for
            // consistency with the per-step re-anchor below (which overwrites
            // every kept cell every iteration regardless).
            let lat_init: Vec<f32> = match &mask_lat {
                Some(mask) => (0..n)
                    .map(|idx| {
                        let m = mask[idx % plane];
                        let kept = (1.0 - sig) * lat0[idx] + sig * noise[idx];
                        m * noise[idx] + (1.0 - m) * kept
                    })
                    .collect(),
                None => lat0.iter().zip(&noise).map(|(&x0, &nz)| (1.0 - sig) * x0 + sig * nz).collect(),
            };
            (lat_init, start, mask_lat, Some(lat0))
        }
    };

    // 5. flow-match sampling over the DiT ------------------------------------
    // int8 on one P40 (default), or full-precision fp32 sharded across both P40s
    // when `hifi` — no quantisation error, at the cost of a second card.
    // Streaming: peak host allocation for the DiT is one tensor, not the
    // whole ~24 GB checkpoint (see `build_adapted`'s identical fix, above).
    let dreader = open_component(&paths.dit).map_err(|e| format!("open dit: {e}"))?;
    let dsrc = crate::import::comfy_source(&dreader, &zcfg);
    {
        let dit = DitEngine::build_from_source(opts.hifi, zcfg, &dsrc, &paths.dit, lh, lw, cap_len, opts.tuning.window_blocks);
        for i in start_step..opts.steps as usize {
            cancel.check()?;
            progress(2 + i as u32, total, if opts.hifi { "sampling (fp32, 2×GPU)" } else { "sampling" });
            let t_dit = (1000.0 - ts[i]) / 1000.0;
            // The reference negates the DiT output before the Euler step
            // (`noise_pred = -noise_pred; scheduler.step(noise_pred, …)`): brain's
            // scheduler is the bare `x + (σ_next−σ)·v`, so we negate here to match.
            let v: Vec<f32> = dit.forward(&lat, &cap, t_dit).iter().map(|&x| -x).collect();
            let dt = sig_full[i + 1] - sig_full[i];
            for (x, &vv) in lat.iter_mut().zip(&v) {
                *x += dt * vv;
            }
            // Inpaint: re-anchor the KEPT region to the input latent noised to the
            // next step's σ, so only the masked region is freely regenerated.
            if let (Some(mask), Some(lat0)) = (&mask_lat, &lat0) {
                let snext = sig_full[i + 1];
                for c in 0..16 {
                    for (p, &mp) in mask.iter().enumerate() {
                        let idx = c * plane + p;
                        let keep = 1.0 - mp;
                        let orig = (1.0 - snext) * lat0[idx] + snext * noise[idx];
                        lat[idx] = mp * lat[idx] + keep * orig;
                    }
                }
            }
        }
    } // dit dropped → free VRAM before the VAE

    // 6. VAE decode ----------------------------------------------------------
    //
    // On the GPU (VRAM): the decoder graph is built over the *latent* dims
    // (`lh × lw`); it upsamples ×8 internally to the `height × wpx` image. Passing
    // the latent dims keeps every buffer small (well under the P40's 2 GiB binding
    // limit), so this runs on-device alongside the DiT.
    progress(total, total, "decoding (VAE)");
    let vtensors = tensors_map(read_component_tensors(&paths.vae).map_err(|e| format!("read vae: {e}"))?);
    let vae = VaeDecoder::from_diffusers(zimage_vae_config(), &vtensors, lh, lw, Some("gpu"));
    let dec_in: Vec<f32> = lat.iter().map(|&x| x / VAE_SCALE + VAE_SHIFT).collect();
    let chw = vae.decode(&dec_in); // [3 · H · W] in [-1, 1]

    // 7. postprocess: [-1,1] → [0,1], CHW → HWC ------------------------------
    let (h, w) = (opts.height as usize, opts.width as usize);
    let hwc = imaging::pixels::chw_signed_to_hwc_unit(&chw, 3, h, w);
    Ok(Image { hwc, w, h })
}

#[cfg(test)]
mod component_tensor_tests {
    use super::*;

    #[test]
    fn reads_a_single_file_and_an_hf_style_directory_the_same_way() {
        let dir = std::env::temp_dir().join(format!("zimage-read-component-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Single-file path (unchanged behavior).
        let file = dir.join("dit.safetensors");
        checkpoint::st::save_safetensors(file.to_str().unwrap(), &[("w".to_string(), vec![2], vec![1.0, 2.0])], &serde_json::Value::Null, None).unwrap();
        let from_file = read_component_tensors(file.to_str().unwrap()).unwrap();
        assert_eq!(from_file.len(), 1);
        assert_eq!(from_file[0].name, "w");

        // Directory path: an HF-style component dir holding one `model.safetensors`
        // (no index) -- the shape a fetched Z-Image `vae/` role uses.
        let subdir = dir.join("component");
        std::fs::create_dir_all(&subdir).unwrap();
        checkpoint::st::save_safetensors(
            subdir.join("model.safetensors").to_str().unwrap(),
            &[("w".to_string(), vec![2], vec![3.0, 4.0])],
            &serde_json::Value::Null,
            None,
        )
        .unwrap();
        let from_dir = read_component_tensors(subdir.to_str().unwrap()).unwrap();
        assert_eq!(from_dir.len(), 1);
        assert_eq!(from_dir[0].data, vec![3.0, 4.0]);

        // The streaming sibling must read the identical bytes from both shapes.
        use checkpoint::TensorSource;
        let streamed_file = open_component(file.to_str().unwrap()).unwrap();
        let mut got = None;
        assert!(streamed_file.with_tensor("w", &mut |d| got = Some(d.to_vec())));
        assert_eq!(got.unwrap(), vec![1.0, 2.0]);

        let streamed_dir = open_component(subdir.to_str().unwrap()).unwrap();
        let mut got = None;
        assert!(streamed_dir.with_tensor("w", &mut |d| got = Some(d.to_vec())));
        assert_eq!(got.unwrap(), vec![3.0, 4.0]);

        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod from_assembly_tests {
    use super::*;

    fn assembly_with_roles(roles: &[(&str, &str)]) -> capability::Assembly {
        capability::Assembly {
            id: "local/s3dit-turbo".to_string(),
            arch: "s3dit".to_string(),
            variant: None,
            roles: roles.iter().map(|(k, v)| (k.to_string(), std::path::PathBuf::from(v))).collect(),
            provenance: Vec::new(),
        }
    }

    /// Every role comes from the [`Assembly`] itself - `text_encoder` maps to
    /// `Paths::qwen`, the one field named differently from its role.
    #[test]
    fn from_assembly_reads_every_role_from_the_assembly() {
        let assembly = assembly_with_roles(&[("dit", "d"), ("vae", "v"), ("text_encoder", "q"), ("tokenizer", "k")]);
        let p = Paths::from_assembly(&assembly).unwrap();
        assert_eq!(p.dit, "d");
        assert_eq!(p.vae, "v");
        assert_eq!(p.qwen, "q");
        assert_eq!(p.tokenizer, "k");
    }

    /// Unreachable for a real `Resolution::Resolved` assembly (the resolver
    /// guarantees every required role is present) - but a missing role must
    /// still be a named error, never a panic.
    #[test]
    fn from_assembly_names_a_missing_role_instead_of_panicking() {
        let assembly = assembly_with_roles(&[("dit", "d"), ("vae", "v"), ("tokenizer", "k")]);
        let err = Paths::from_assembly(&assembly).unwrap_err();
        assert!(err.contains("text_encoder"), "{err}");
    }
}

#[cfg(test)]
mod encoder_scheduling_tests {
    use super::*;

    /// A resident keys its instance on the tuning and reads it back at
    /// activation, so the key must round-trip every field and, living inside a
    /// `:`-separated instance key, contain no `:`.
    #[test]
    fn tuning_key_round_trips_every_field() {
        let tuned = Tuning { encoder_gpu: Some(1), encoder_resident: true, encoder_fp32_split: true, encoder_cut: Some(20), window_blocks: 5, attention: AttentionMode::Flash };
        for t in [Tuning::default(), tuned.clone()] {
            assert!(!t.key().contains(':'), "{}", t.key());
            assert_eq!(Tuning::from_key(&t.key()), Some(t));
        }
        assert_ne!(Tuning::default().key(), tuned.key(), "two tunings are two builds");
        assert_eq!(Tuning::from_key("enc=x"), None);
        assert_eq!(Tuning::from_key("bogus=1"), None);
    }

    /// The scheduling decision the OOM fix hinges on: on-demand exactly when
    /// the encoder shares the DiT's own card, never when it has a card of
    /// its own, and never when the caller explicitly opted back into the
    /// old both-resident behaviour.
    #[test]
    fn on_demand_exactly_when_sharing_the_dits_card() {
        assert!(encoder_on_demand(0, 0, false), "same card as the DiT -> on-demand");
        assert!(!encoder_on_demand(1, 0, false), "a separate card -> resident (no conflict to avoid)");
        assert!(!encoder_on_demand(0, 0, true), "an opted-in resident encoder stays resident even on the same card");
        assert!(!encoder_on_demand(1, 0, true), "override + separate card -> still resident");
    }

    /// With no explicit encoder card, the encoder must not
    /// default to a CPU-resident fp32 build (~16 GB, never dropped) on a box
    /// with exactly one GPU: there is no "separate bulk card" for CPU to be
    /// conserving VRAM against, so CPU-by-default is strictly worse than
    /// sharing the DiT's own card (smaller int8 footprint, on-demand, and
    /// dropped before the DiT builds) -- this is the "automatic regardless
    /// of machine shape" requirement, not a magic env var the caller must
    /// know to set. A box with exactly two GPUs is the same story: the
    /// non-DiT card is not a guess (there is exactly one), so it defaults
    /// there too, rather than leaving it idle while the encoder runs a
    /// multi-minute CPU forward. Three or more GPUs is where a real
    /// multi-way choice exists and picking one automatically would be
    /// guessing, so that keeps today's CPU default.
    #[test]
    fn default_bulk_gpu_prefers_an_unambiguous_gpu_over_cpu() {
        assert_eq!(default_bulk_gpu(None, 0, &[0]), Some(0), "one GPU total -> share it with the DiT");
        assert_eq!(default_bulk_gpu(None, 2, &[2]), Some(2), "one GPU total -> that GPU is dit_gpu, share it");
        assert_eq!(default_bulk_gpu(None, 0, &[0, 1]), Some(1), "two GPUs -> the other one is unambiguous");
        assert_eq!(default_bulk_gpu(None, 1, &[0, 1]), Some(0), "two GPUs, DiT on the second -> default to the first");
        assert_eq!(default_bulk_gpu(None, 0, &[0, 1, 2]), None, "three+ GPUs -> genuinely ambiguous, keep the CPU default");
        assert_eq!(default_bulk_gpu(None, 0, &[]), None, "no GPU probed -> nothing to default to");
        assert_eq!(default_bulk_gpu(Some(1), 0, &[0]), Some(1), "an explicit choice is never overridden");
    }

    /// The number the residency layer budgets against must be the number
    /// `ZImageDitWindowed` actually allocates: exact arithmetic over
    /// `ZImageConfig::turbo()`'s real shape (dim 3840, hidden 10240,
    /// head_dim 128), not a rough guess. `window=2` -> 2 main blocks + the
    /// 4 fully-resident refiner blocks (2 noise + 2 context) = 6 blocks'
    /// worth of weights + a flat 256 MiB overhead allowance.
    #[test]
    fn windowed_dit_vram_bytes_matches_the_real_turbo_shape_exactly() {
        let cfg = ZImageConfig::turbo();
        let per_block_bytes: u64 = (4 * 3840 * 3840 + 2 * 128 + 3 * 10240 * 3840 + 4 * 3840) * 4;
        let want = per_block_bytes * 6 + (256u64 << 20);
        assert_eq!(windowed_dit_vram_bytes(&cfg, 2), want);
        assert_eq!(want, 4_515_543_040, "sanity-check the hand-derived constant itself");
    }

    /// `window >= n_layers` must cost exactly what full residency costs:
    /// every block (refiners + all 30 main layers) resident, no smaller and
    /// no larger a number than `ZImageDit`'s own equivalent build allocates.
    #[test]
    fn windowed_dit_vram_bytes_with_a_full_window_covers_every_block() {
        let cfg = ZImageConfig::turbo();
        let per_block_bytes: u64 = (4 * 3840 * 3840 + 2 * 128 + 3 * 10240 * 3840 + 4 * 3840) * 4;
        let want = per_block_bytes * (30 + 4) + (256u64 << 20);
        assert_eq!(windowed_dit_vram_bytes(&cfg, 30), want);
        // An oversized window clamps to n_layers, not the requested value.
        assert_eq!(windowed_dit_vram_bytes(&cfg, 999), want);
    }

    #[test]
    fn image_token_count_matches_the_per_token_pixel_ratio_check_image_size_uses() {
        let cfg = ZImageConfig::turbo();
        // 960x640 at patch_size 2 -> per_token = 16px -> 60x40 tokens.
        assert_eq!(image_token_count(&cfg, 960, 640), 60 * 40);
        assert_eq!(image_token_count(&cfg, 1024, 1024), 64 * 64);
    }

    /// [`int8_dit_device_bytes`] must be strictly larger than the weights-only
    /// [`int8_cache_bytes_estimate`] (it adds scratch, never subtracts) and
    /// must grow with resolution/caption length - a placement-facing number
    /// that does not react to the actual output size would silently under-cost
    /// a large image the way the pre-fix `vae_on_cpu` heuristic silently
    /// over-corrected for one.
    #[test]
    fn int8_dit_device_bytes_grows_with_output_size_and_exceeds_weights_alone() {
        let cfg = ZImageConfig::turbo();
        let weights = int8_cache_bytes_estimate(&cfg);
        let small = int8_dit_device_bytes(&cfg, 512, 512, 128);
        let large = int8_dit_device_bytes(&cfg, 1024, 1024, 512);
        assert!(small > weights, "must add scratch on top of weights: {small} vs {weights}");
        assert!(large > small, "a bigger image + longer caption must cost more: {large} vs {small}");
    }

    /// `place_pipeline_parts` with no policy installed (this test's own
    /// process, like any other unit test in this crate) falls back to
    /// `gpu_core::devices::place`'s own documented no-placer behaviour: every
    /// part lands on the SAME device the caller would have got anyway - a
    /// real GPU index if this machine has one and it is the ambient default,
    /// `Home::Cpu` otherwise, which `place_pipeline_parts` then REFUSES for
    /// `dit`/`vae` (neither has a CPU tier at these shapes) rather than
    /// silently misreading it as GPU 0. Both outcomes are legitimate
    /// depending on whether this process sees a GPU, so this only checks the
    /// one property that must hold in EITHER case: when it does resolve,
    /// `dit`/`te`/`vae` all agree on the SAME single device, since the
    /// no-placer fallback has no way to tell them apart. The real
    /// budget-aware routing through `crates/cli/src/placement.rs::
    /// BudgetPlacer` is gated at ITS OWN layer (see that module's tests) and
    /// by the real-hardware run this change was validated against.
    #[test]
    fn place_pipeline_parts_with_no_policy_installed_agrees_with_the_ambient_default() {
        match place_pipeline_parts(1 << 30, 1 << 30, 1 << 20, None) {
            Ok((dit_gpu, enc_gpu, vae_gpu)) => {
                assert_eq!(enc_gpu, Some(dit_gpu), "no-placer fallback must not split parts across devices it cannot tell apart");
                assert_eq!(vae_gpu, dit_gpu);
            }
            Err(e) => assert!(e.contains("dit") || e.contains("vae"), "a refusal must name which part landed on Cpu: {e}"),
        }
    }

    /// An explicit encoder card always wins outright, without
    /// even asking the placer to consider the encoder - `enc_gpu` echoes it
    /// back verbatim regardless of cost or a `BudgetPlacer`'s own opinion.
    #[test]
    fn place_pipeline_parts_never_overrides_an_explicit_encoder_choice() {
        match place_pipeline_parts(1 << 30, 1 << 30, 1 << 20, Some(7)) {
            Ok((_, enc_gpu, _)) => assert_eq!(enc_gpu, Some(7)),
            // No adapter in this test process -> `dit`/`vae` refuse Cpu, same
            // as the sibling test above; either outcome proves the explicit
            // value was never routed through cost-based placement.
            Err(e) => assert!(e.contains("dit") || e.contains("vae"), "{e}"),
        }
    }

    /// `hifi_cost_bytes` picks the windowed estimate on a one-GPU box and
    /// the unchanged 2-GPU-shard estimate otherwise; the encoder's RAM
    /// figure is the same either way (the hifi path's encoder is
    /// CPU-resident regardless of GPU count today).
    #[test]
    fn hifi_cost_bytes_switches_on_gpu_count_and_keeps_the_shard_estimate_unchanged() {
        let (vram_1gpu, ram_1gpu) = hifi_cost_bytes(1, DEFAULT_WINDOW_BLOCKS);
        let (vram_2gpu, ram_2gpu) = hifi_cost_bytes(2, DEFAULT_WINDOW_BLOCKS);
        assert_eq!(vram_1gpu, windowed_dit_vram_bytes(&ZImageConfig::turbo(), DEFAULT_WINDOW_BLOCKS));
        assert_eq!(vram_2gpu, 24 << 30);
        assert_eq!(ram_1gpu, ram_2gpu);
        assert!(vram_1gpu < vram_2gpu, "the windowed estimate must be dramatically smaller, or the whole fix is pointless");
    }

    /// A real, non-zero, roughly-5-GB-at-Turbo's-shape number — not a
    /// placeholder. `estimate_at(Warm)` reporting `0` for a cache that
    /// actually holds several GB would defeat the entire point of the
    /// figure (an OOM the budgeting layer thinks can't happen).
    #[test]
    fn int8_cache_bytes_estimate_is_a_real_multi_gigabyte_number_at_turbo_shape() {
        let bytes = int8_cache_bytes_estimate(&ZImageConfig::turbo());
        assert!(bytes > 4 << 30, "expected multiple GB, got {} bytes", bytes);
        assert!(bytes < 8 << 30, "expected the DOMINANT term only, not double-counted, got {} bytes", bytes);
    }
}

#[cfg(test)]
mod caption_capacity_tests {
    use super::*;

    /// The invariant this pipeline owes its callers: a prompt too long for the
    /// resident's built capacity is REFUSED, by name, with both numbers in the
    /// message - never conditioned on its first `cap_len` tokens behind a
    /// warning, which produced an image of a fragment of what was asked for.
    #[test]
    fn an_over_capacity_prompt_is_refused_not_truncated() {
        let err = fit_caption(vec![7u32; 65], 64).unwrap_err();
        for needle in ["65", "64", "cap_len"] {
            assert!(err.contains(needle), "refusal must name {needle}: {err}");
        }
    }

    #[test]
    fn a_prompt_within_capacity_is_masked_padded_to_it() {
        let (ids, content) = fit_caption(vec![1, 2, 3], 6).unwrap();
        assert_eq!((content, ids), (3, vec![1, 2, 3, PAD_TOKEN, PAD_TOKEN, PAD_TOKEN]));
        // Exactly at capacity is not an overflow: no padding, no refusal.
        let (ids, content) = fit_caption(vec![1, 2, 3], 3).unwrap();
        assert_eq!((ids.len(), content), (3, 3));
    }

    #[test]
    fn an_absurd_step_count_is_refused_by_name() {
        let err = check_steps(MAX_STEPS + 1).unwrap_err();
        for needle in [&(MAX_STEPS + 1).to_string(), &MAX_STEPS.to_string()] {
            assert!(err.contains(needle.as_str()), "refusal must name {needle}: {err}");
        }
        assert!(check_steps(MAX_STEPS).is_ok(), "exactly at the ceiling is not an overflow");
    }

    /// The default capacity has to fit the prompts this model is actually
    /// given. One paragraph of scene description measures **324** caption
    /// tokens through Z-Image-Turbo's own Qwen chat template (the measurement
    /// that exposed the truncation), so the default must clear that with room
    /// left for a longer one.
    #[test]
    fn the_default_capacity_covers_a_real_descriptive_prompt_with_headroom() {
        const MEASURED: usize = 324;
        assert!(fit_caption(vec![9; MEASURED], DEFAULT_CAP_LEN as usize).is_ok());
        assert!(
            DEFAULT_CAP_LEN as usize >= MEASURED + MEASURED / 4,
            // perf-number: capacity headroom arithmetic over a token count, not a timing
            "DEFAULT_CAP_LEN {DEFAULT_CAP_LEN} leaves under 25% headroom over a measured {MEASURED}-token prompt"
        );
    }

    /// The capacity is bounded by the DiT's own axis-0 RoPE table, and
    /// `dit::rope::tables_for_ids` ASSERTS that bound - a panic mid-build, not
    /// an error a caller can act on - so the build path must reject an
    /// impossible capacity itself, before allocating anything.
    #[test]
    fn a_capacity_past_the_rope_axis_is_rejected_by_name() {
        let cfg = ZImageConfig::turbo();
        let max = max_cap_len(&cfg, 1);
        assert!(check_cap_len(&cfg, max, 1).is_ok());
        assert!(check_cap_len(&cfg, 0, 1).is_err(), "a zero-token caption capacity is not buildable");
        let err = check_cap_len(&cfg, max + 1, 1).unwrap_err();
        assert!(err.contains("cap_len") && err.contains(&max.to_string()), "{err}");
        assert!(DEFAULT_CAP_LEN <= max, "the default must be buildable");
    }

    /// The axis-0 RoPE ids `crate::model::preprocess` assigns for `n_frames`
    /// latent frames at capacity `cap_len`: caption token `i` → `1+i`, image
    /// row `fi` → `cap_len+1+fi`. One frame's worth is enough to expose the
    /// bound, because the IMAGE stream is what reaches furthest.
    fn axis0_ids(cap_len: u32, n_frames: u32) -> Vec<u32> {
        let mut ids: Vec<u32> = (0..cap_len).flat_map(|i| [1 + i, 0, 0]).collect();
        ids.extend((0..n_frames.max(1)).flat_map(|fi| [cap_len + 1 + fi, 0, 0]));
        ids
    }

    /// An advertised maximum must be one that actually BUILDS. The furthest
    /// axis-0 id is an image token's `cap_len+1+fi`, not a caption's own
    /// `1+i`, so the last usable capacity is one *below* `axes_lens[0] -
    /// n_frames`. Advertising that value instead panicked
    /// `dit::rope::tables_for_ids` on the first forward - the exact failure
    /// `check_cap_len` exists to replace with a named refusal, reachable both
    /// through the `cap_len` param and through any edit-action prompt that
    /// happens to tokenize to exactly that length.
    #[test]
    fn the_advertised_max_capacity_is_one_the_rope_tables_actually_accept() {
        let cfg = ZImageConfig::turbo();
        let rope = cfg.rope();
        for frames in [1u32, 2, 3] {
            let max = max_cap_len(&cfg, frames);
            // Must not panic: this is the graph a build at `max` records.
            dit::rope::tables_for_ids(&rope, &axis0_ids(max, frames), 3);
            assert!(check_cap_len(&cfg, max, frames).is_ok());
            assert!(check_cap_len(&cfg, max + 1, frames).is_err(), "max+1 must be refused, not left to assert");
            assert_eq!(
                max + 1 + frames,
                cfg.axes_lens[0],
                "max+1 is exactly the first capacity whose last image-token id lands outside the axis-0 table"
            );
        }
    }

    /// The image axes are bounded the same way and were not checked at all:
    /// `width`/`height` were only required to be multiples of 16, so a
    /// perfectly valid multiple of 16 one step past the table tripped the same
    /// `pos < axes_lens[a]` assert.
    #[test]
    fn an_output_size_past_the_image_rope_axes_is_rejected_by_name() {
        let cfg = ZImageConfig::turbo();
        let (mw, mh) = max_image_size(&cfg);
        let per_token = 8 * cfg.patch_size; // VAE stride 8, then the DiT patch
        assert_eq!((mw / per_token, mh / per_token), (cfg.axes_lens[2], cfg.axes_lens[1]));

        assert!(check_image_size(&cfg, mw, mh).is_ok(), "the advertised maximum must be buildable");
        // The last ids a build at that size records - must not panic.
        dit::rope::tables_for_ids(&cfg.rope(), &[1, mh / per_token - 1, mw / per_token - 1], 3);

        for (w, h) in [(mw + per_token, mh), (mw, mh + per_token)] {
            let err = check_image_size(&cfg, w, h).unwrap_err();
            assert!(err.contains(&mw.to_string()) || err.contains(&mh.to_string()), "the refusal must name the bound: {err}");
        }
        // The multiple-of-16 rule this subsumes still holds, and zero is not a size.
        assert!(check_image_size(&cfg, 1000, 1024).is_err());
        assert!(check_image_size(&cfg, 1024, 0).is_err());
        assert!(check_image_size(&cfg, 1024, 1024).is_ok());
    }
}

#[cfg(test)]
mod latent_mask_tests {
    use super::*;

    /// The outpaint canvas is the input placed at `(l, t)`, every border pixel
    /// replicating the nearest edge pixel, the total rounded up to a multiple of
    /// 16 on the right/bottom; the mask is 0 over the original and 1 elsewhere.
    /// Pinned on an odd-sized image against a per-pixel clamp, with borders on
    /// every side and a non-multiple-of-16 total so the round-up is exercised.
    #[test]
    fn outpaint_canvas_replicates_the_edge_and_masks_the_border() {
        let gpu = gpu_core::testgpu::private(imaging::PIPELINES);
        let ctx = imaging::Ctx::new(&gpu);
        let (w, h) = (5usize, 3usize);
        let border = imaging::device::Border { left: 4, right: 2, top: 3, bottom: 1 };
        let (l, t) = (border.left as usize, border.top as usize);
        let img: Vec<f32> = (0..w * h * 3).map(|i| (i as f32 * 0.37).fract()).collect();
        assert_eq!(outpaint_size(w, h, border).unwrap(), (16, 16), "11 -> 16 wide, 7 -> 16 tall");
        let (canvas, mask, nw, nh) = build_outpaint_canvas(&ctx, &img, w, h, border).unwrap();
        assert_eq!((nw, nh), (16, 16));
        assert_eq!((canvas.len(), mask.len()), (nw * nh * 3, nw * nh));
        for y in 0..nh {
            for x in 0..nw {
                let sx = (x as i64 - l as i64).clamp(0, w as i64 - 1) as usize;
                let sy = (y as i64 - t as i64).clamp(0, h as i64 - 1) as usize;
                for c in 0..3 {
                    assert_eq!(canvas[(y * nw + x) * 3 + c], img[(sy * w + sx) * 3 + c], "canvas ({x},{y}) c{c}");
                }
                let inside = x >= l && x < l + w && y >= t && y < t + h;
                assert_eq!(mask[y * nw + x], if inside { 0.0 } else { 1.0 }, "mask ({x},{y})");
            }
        }
    }

    /// The pipeline's guard against a border that would overflow or exceed the
    /// device's addressable range.
    #[test]
    fn an_unaddressable_outpaint_canvas_is_refused() {
        let huge = imaging::device::Border { left: u32::MAX, right: u32::MAX, top: 0, bottom: 0 };
        assert!(outpaint_size(8, 8, huge).is_err());
    }

    /// The host pair this replaced, kept as the oracle: integer-window mean
    /// down to the latent grid, then a separable box clamped at the border.
    fn host_latent_mask(mask: &[f32], w: usize, h: usize, lw: usize, lh: usize, radius: usize) -> Vec<f32> {
        let (sx, sy) = (w / lw, h / lh);
        let mut ds = vec![0f32; lw * lh];
        for ly in 0..lh {
            for lx in 0..lw {
                let mut s = 0.0;
                for yy in 0..sy {
                    for xx in 0..sx {
                        s += mask[(ly * sy + yy) * w + (lx * sx + xx)];
                    }
                }
                ds[ly * lw + lx] = s / (sx * sy) as f32;
            }
        }
        if radius == 0 {
            return ds;
        }
        let win = (2 * radius + 1) as f32;
        let tap = |i: usize, d: usize, n: usize| (i + d).saturating_sub(radius).min(n - 1);
        let mut rows = vec![0f32; lw * lh];
        for y in 0..lh {
            for x in 0..lw {
                rows[y * lw + x] = (0..=2 * radius).map(|d| ds[y * lw + tap(x, d, lw)]).sum::<f32>() / win;
            }
        }
        let mut out = vec![0f32; lw * lh];
        for y in 0..lh {
            for x in 0..lw {
                out[y * lw + x] = (0..=2 * radius).map(|d| rows[tap(y, d, lh) * lw + x]).sum::<f32>() / win;
            }
        }
        out
    }

    /// `latent_mask` is the old host downsample-then-feather: the VAE's exact
    /// eightfold ratio and the border-clamped ramp, within the round-off of the
    /// longest summation chain (an 8x8 window, then two `2r+1` box passes; the
    /// device does the box as one `(2r+1)^2` sum with a rounded weight).
    #[test]
    fn latent_mask_matches_the_host_downsample_and_clamped_feather() {
        let gpu = gpu_core::testgpu::private(imaging::PIPELINES);
        let ctx = imaging::Ctx::new(&gpu);
        let (lw, lh) = (6usize, 5usize);
        let (w, h) = (lw * 8, lh * 8);
        let mut st = 7u32;
        let m: Vec<f32> = (0..w * h)
            .map(|_| {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (st >> 8) as f32 / (1u32 << 24) as f32
            })
            .collect();
        for radius in [0usize, 1, 3] {
            let got = latent_mask(&ctx, &m, w, h, lw, lh, radius as u32).unwrap();
            let want = host_latent_mask(&m, w, h, lw, lh, radius);
            let k = 2 * radius + 1;
            let bound = brain_testutil::rounding::agreement_bound(64 + 1 + k * k + 2 * k + 2, 1.0);
            let worst = got.iter().zip(&want).map(|(a, b)| f64::from((a - b).abs())).fold(0.0, f64::max);
            assert!(worst <= bound, "radius {radius}: max abs diff {worst:e} exceeds {bound:e}");
        }
    }
}
