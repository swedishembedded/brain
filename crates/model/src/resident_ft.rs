// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full fine-tuning of language models in bf16 and FP8 for its
// clients. If your team needs expertise in training every weight of a large model on a fixed accelerator budget,
// with the master copy and optimizer state off the device, then you can procure our services by sending an email
// to info@swedishembedded.com.

//! **Resident low-precision full fine-tuning**: the linear weights of a model live on the device in the
//! encoding they are served in (bf16 or block-scaled FP8, as [`Weight`] tiers every forward and `dX` product
//! already runs), their gradients come from [`Ops::weight_grad`], and the update runs against a
//! higher-precision MASTER copy that lives off the device together with the optimizer state.
//!
//! ```text
//!   device                                        host (or a file)
//!   Weight (bf16 / fp8 + scales)  <-- encode --   master (f32 or bf16) + moments (f32 / bf16 / int8)
//!   dW (f32 or bf16, accumulating) --- tile ---> TrainState::update_tensor
//! ```
//!
//! Per step: the backward accumulates each tensor's `dW` ([`ResidentFullFt::weight_grad`]); [`ResidentFullFt::step`]
//! multiplies by the clip and accumulation scale, updates the master tile by tile and re-encodes the stored
//! value into the device weight in place ([`crate::ops::rewrite_tile`]). The stored value is the quantization
//! of the master (the straight-through reading of quantization-aware training: the gradient taken at the
//! quantized value updates the master).
//!
//! A trainer that finishes tensors one layer at a time uses [`ResidentFullFt::layered_step`]: each
//! tensor is updated as soon as its gradient is complete, the new values wait in an
//! [`optim::deferred::DeferredPublish`] store and reach the device together once every gradient of the step
//! has been taken, so all gradients see one parameter version.
//!
//! **Layer streaming** ([`LayerWindow`]): when the weights do not all fit, only a window of layers is resident. The stored
//! value of every tensor lives on the host in its device encoding; a layer is copied into one of a bounded set of
//! device slots ([`ResidentFullFt::load_layer`]) when the forward or backward reaches it, and a layer's weights are
//! updated between the backward segments, as soon as its gradient is complete ([`ResidentFullFt::finish_layer`]).
//! The global clip norm is measured on the device. Two forms: [`ClipPass::TwoPass`] runs the backward twice (the first
//! pass only measures, so the second applies the exact global multiplier and the result equals the resident step bit
//! for bit), [`ClipPass::Running`] runs it once and clips each layer by the norm accumulated so far (never harder than
//! the global clip). No gradient outlives its layer, so a step is one micro-batch.
//!
//! **Tables** ([`ResidentRole::Table`]: the embedding table, an untied LM head) live in the same state, in bf16 with
//! the master and moments off the device like the linears, so a full fine-tune holds no fp32 `[vocab, d]` value,
//! gradient or moment on the device. They are resident for the whole step; a layer-streamed step updates them once
//! the backward is complete, by the same multiplier as the parameters outside this state.
//!
//! Nothing here names a model. A model contributes the [`ResidentSpec`] of its linears and tables and a
//! [`checkpoint::TensorSource`] of initial values; the planner refuses a configuration that does not fit
//! before the first byte is allocated (`ResidentFullFt::demands`).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;

use checkpoint::packed::{CodecRegistry, FloatFormat, QuantEncoding, TensorDescriptor, TensorSink, Tile, TileBuf};
use checkpoint::TensorSource;
use gpu_core::{DeviceBuffer, Gpu};
use optim::checkpoint::{CheckpointDir, RunState};
use optim::codec::Rounding;
use optim::deferred::DeferredPublish;
use optim::encoded::{aligned_tile, export_values, EncodedValues, ExportReport};
use optim::projected::{MomentTransport, ProjectedMoments, ProjectedShape, ProjectionScale};
use optim::rule::Rule;
use optim::Adam;
use optim::storage::{BlockStateStorage, MemBacking};
use optim::streamed::{tensor_layout, ParamTiles, StepReport};
use optim::trainstate::{TrainState, TrainStateConfig};
use paramstore::precision::{GradDtype, MasterPolicy, ParamPrecision, PrecisionPolicy, StateFormat, ValueDtype};
use gpu_core::Step;

use optim::gradnorm::{DeviceGradNorm, NormItem};
use crate::memplan::{self, Authorized, Capacity, Category, Demand, Lever, PlanError, Variant};
use crate::ops::{rewrite_tile, DeviceIo, DeviceWeightSink, Ops, Weight};
use crate::projgrad::{Basis, BasisFit, DeviceBasis, WeightGrad};

/// The resident storage format of the trained weights.
///
/// The narrow formats ([`Self::Int8`], [`Self::Nf4`]) make this quantization-aware training: the forward runs on
/// the quantized weight, the gradient taken there updates the master (the straight-through estimator), and the
/// stored weight is re-quantized from the master after every step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentValue {
    /// f32, the value its own master: what a model whose kernels read f32 weights trains with when its layers stream
    /// through a window or its state lives off the device.
    F32,
    Bf16,
    /// OCP FP8 E4M3 with one scale per `block x block` tile.
    Fp8E4M3 { block: u32 },
    /// Signed int8 with one f32 scale per 32 elements (`Weight::I8`).
    Int8,
    /// NF4 codes with one f32 scale per 32 elements (`Weight::NF4`).
    Nf4,
}

impl ResidentValue {
    pub fn encoding(self) -> QuantEncoding {
        match self {
            ResidentValue::F32 => QuantEncoding::f32(),
            ResidentValue::Bf16 => QuantEncoding::bf16(),
            ResidentValue::Fp8E4M3 { block } => QuantEncoding::fp8_e4m3_tiled(block),
            ResidentValue::Int8 => QuantEncoding::int8_blocked(32),
            ResidentValue::Nf4 => QuantEncoding::nf4_blocked(32),
        }
    }

    /// The device words a `[n, k]` weight of this format holds: payload plus, for FP8, one f32 scale per tile
    /// (the device widens bf16 scales to f32).
    pub fn device_bytes(self, n: u64, k: u64) -> u64 {
        match self {
            ResidentValue::F32 => 4 * n * k,
            ResidentValue::Bf16 => 2 * n * k,
            ResidentValue::Fp8E4M3 { block } => (n * k).div_ceil(4) * 4 + 4 * n.div_ceil(block as u64) * k.div_ceil(block as u64),
            ResidentValue::Int8 => n * k + 4 * (n * k / 32),
            ResidentValue::Nf4 => (n * k).div_ceil(8) * 4 + 4 * (n * k / 32),
        }
    }

    /// Row-length multiple a weight of this format needs.
    fn k_multiple(self) -> u32 {
        match self {
            ResidentValue::F32 => 1,
            ResidentValue::Bf16 => 2,
            ResidentValue::Fp8E4M3 { .. } => 4,
            ResidentValue::Int8 | ResidentValue::Nf4 => 32,
        }
    }
}

/// How the trained weights, their gradients, their master copy and the optimizer state are held.
#[derive(Clone, Debug)]
pub struct ResidentFtConfig {
    pub value: ResidentValue,
    /// Format of the master copy; a resident low-precision value needs one (`None` is refused: updates smaller
    /// than the value's spacing would vanish), and an f32 value is its own (anything but `None` is refused).
    pub master: MasterPolicy,
    pub state: StateFormat,
    pub rule: Rule,
    pub grad: GradDtype,
    /// Stochastic rounding of the optimizer state and master (not of the stored value, which is the nearest
    /// quantization of the master).
    pub stochastic_state: bool,
    pub seed: Option<u64>,
    /// Requested host tile, in elements; raised to what the value encoding can be written in.
    pub tile_elems: usize,
    /// Directory for the on-disk optimizer state; `None` keeps it in memory.
    pub state_dir: Option<PathBuf>,
    /// Hold the updated values in an [`optim::deferred::DeferredPublish`] store and publish them together once every
    /// tensor of the step is updated, as a trainer that updates tensors while their gradients are still being
    /// produced must. The result is the same bits; the price is one f32 copy of the resident weights in host memory.
    pub defer_publication: bool,
    /// Layer streaming: keep only a window of layers on the device and the stored values on the host. `None` keeps
    /// every layer resident.
    pub window: Option<LayerWindow>,
    /// How a layer-streamed step clips by the global gradient norm.
    pub clip_pass: ClipPass,
    /// Parameter sharding (ZeRO-3) over a data-parallel group: each rank holds its slice of every layer's and
    /// table's master, moments and bf16 value on the card instead of the whole model's state on the host; a layer is
    /// gathered into its window slots where the forward or the backward uses it, its gradient is reduce-scattered to
    /// its owners once complete, and each owner updates its slice ([`crate::zero`]). Needs a window, bf16 values and
    /// gradients, an f32 master and f32 AdamW state. `None`: this rank holds the whole state.
    #[cfg(not(target_arch = "wasm32"))]
    pub shard: Option<crate::zero::ShardGroup>,
}

/// The layers a layer-streamed build keeps on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerWindow {
    /// Layers resident per tensor shape (at least one); two lets a loader overlap the next layer with the current.
    pub layers: u32,
}

/// How a layer-streamed step applies the global gradient-norm clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipPass {
    /// Measure the global norm in a first backward pass, update in a second: exact, one extra backward.
    TwoPass,
    /// Update in the only backward pass, clipping each layer by the norm accumulated so far: never harder than the
    /// global clip, equal to it when nothing clips.
    Running,
}

/// What a backward pass over the layers of a layer-streamed build does with each finished layer gradient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StreamPass {
    /// Measure the gradient norm on the device; no update.
    Measure,
    /// Update with a multiplier decided beforehand (the global clip of a [`StreamPass::Measure`] pass, and the
    /// accumulation scale).
    Update { lr: f32, grad_multiplier: f32 },
    /// Update with the multiplier of the norm accumulated so far: that of the layers finished and of any gradients
    /// outside this state the trainer added with [`ResidentFullFt::add_external_sum_sq`].
    Running { lr: f32, clip: Option<f32>, extra_scale: f32 },
}

/// What a finished pass measured or did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassReport {
    /// The optimizer step the pass applied (0 for a measuring pass).
    pub step: u32,
    /// Sum of squares of the gradients this state holds: all of them after a measuring pass, those of the layers
    /// seen so far after a running one.
    pub sum_sq: f64,
    /// The smallest gradient multiplier a layer was updated with (1.0 for a measuring pass).
    pub min_multiplier: f32,
}

impl ResidentFtConfig {
    fn precision(&self) -> ParamPrecision {
        let value = if self.value == ResidentValue::F32 { ValueDtype::F32 } else { ValueDtype::Bf16 };
        ParamPrecision { value, grad: self.grad, state: self.state, master: self.master, stochastic_rounding: self.stochastic_state }
    }
}

/// One resident tensor of shape `[n, k]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentSpec {
    pub name: String,
    pub n: u32,
    pub k: u32,
    pub role: ResidentRole,
    /// How the device copy is read: in the stored encoding, or widened to f32 ([`Self::read_as_f32`]).
    pub read: DeviceRead,
    /// How this tensor's gradient is held: whole, or only in a low-rank basis ([`WeightGrad`]).
    pub grad: WeightGrad,
    /// Projected tensors that name one group form their gradients in one shared basis ([`Self::sharing_basis`]).
    pub basis_group: Option<String>,
}

/// How the device holds a tensor's stored value for the model's kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceRead {
    /// In its stored encoding ([`ResidentFtConfig::value`]): the model's products read that [`Weight`] tier.
    Stored,
    /// Widened to f32 as its layer loads: for a model whose kernels read f32 weights while the stored value, its host
    /// copy and its transfers stay in the narrower encoding. The weight the forward reads is the stored value exactly
    /// (bf16 widens without rounding), the gradient taken there updates the master as for any narrower value.
    F32,
}

/// What a resident tensor is to the model, which decides its encoding and when a layer-streamed build holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentRole {
    /// A linear `y = x W^T` of one layer, held in the configured [`ResidentFtConfig::value`]. A layer-streamed build
    /// loads and updates the tensors of a layer together.
    Linear { layer: u32 },
    /// A `[rows, width]` table of the whole model: the embedding table, an untied LM head. Held in bf16 under any
    /// narrower linears' encoding (the embedding gather reads a float table, and a narrower head is the precision floor
    /// no trainer here goes below) and in f32 beside f32 linears, kept on the device for the whole step even when the layers stream, and updated once
    /// the backward is complete: in a layer-streamed step together with the parameters outside this state, by the
    /// same multiplier.
    Table,
}

impl ResidentSpec {
    pub fn linear(name: impl Into<String>, n: u32, k: u32, layer: u32) -> ResidentSpec {
        ResidentSpec { name: name.into(), n, k, role: ResidentRole::Linear { layer }, read: DeviceRead::Stored, grad: WeightGrad::Dense, basis_group: None }
    }

    pub fn table(name: impl Into<String>, rows: u32, width: u32) -> ResidentSpec {
        ResidentSpec { name: name.into(), n: rows, k: width, role: ResidentRole::Table, read: DeviceRead::Stored, grad: WeightGrad::Dense, basis_group: None }
    }

    /// This tensor's device copy widened to f32 ([`DeviceRead::F32`]). Only a layer-streamed linear takes it: its slot
    /// is rewritten from the stored value every time the layer loads.
    pub fn read_as_f32(mut self) -> ResidentSpec {
        self.read = DeviceRead::F32;
        self
    }

    /// Form this linear's gradient in a basis of `rank` input directions ([`WeightGrad::Projected`]): the build holds
    /// an `[n, rank]` gradient instead of `[n, k]`, [`ResidentFullFt::set_basis`] supplies the basis and
    /// [`ResidentFullFt::weight_grad`] forms `Gamma^T X Q`. Only a resident, f32-gradient linear of an AdamW build
    /// takes it. [`ResidentFullFt::step`] updates it with AdamW in the basis (`optim::projected`) beside the dense
    /// tensors, under one global clip; its moments are `[n, rank]` and `[n]` host floats, not dense slots.
    pub fn projected(mut self, rank: u32) -> ResidentSpec {
        self.grad = WeightGrad::Projected { rank };
        self
    }

    /// Form this projected tensor's gradient in the basis `group` names, shared with every tensor of the same group
    /// (the projections that contract over one activation: query, key and value; gate and up). The group is one basis,
    /// held on the device once; each member keeps its own gradient and moments. Its members share a width and a rank.
    pub fn sharing_basis(mut self, group: impl Into<String>) -> ResidentSpec {
        self.basis_group = Some(group.into());
        self
    }

    /// The layer of a linear; `None` for a table.
    pub fn layer(&self) -> Option<u32> {
        match self.role {
            ResidentRole::Linear { layer } => Some(layer),
            ResidentRole::Table => None,
        }
    }

    pub fn is_table(&self) -> bool {
        self.role == ResidentRole::Table
    }

    /// The encoding this tensor is held in under `cfg`.
    pub fn value(&self, cfg: &ResidentFtConfig) -> ResidentValue {
        match self.role {
            ResidentRole::Linear { .. } => cfg.value,
            ResidentRole::Table if cfg.value == ResidentValue::F32 => ResidentValue::F32,
            ResidentRole::Table => ResidentValue::Bf16,
        }
    }

    fn numel(&self) -> usize {
        self.n as usize * self.k as usize
    }

    /// Elements of this tensor's gradient buffer: `n * k` dense, `n * rank` projected.
    fn grad_numel(&self) -> usize {
        self.grad.numel(self.n, self.k)
    }

    fn is_projected(&self) -> bool {
        matches!(self.grad, WeightGrad::Projected { .. })
    }

    /// Whether `basis` is one this tensor's projected gradient can be formed in: its rank, over its K.
    fn check_basis(&self, basis: &Basis) -> Result<(), String> {
        match self.grad {
            WeightGrad::Projected { rank } if rank as usize == basis.rank() && self.k as usize == basis.width() => Ok(()),
            WeightGrad::Projected { rank } => Err(format!("{}: a basis of rank {} over width {} for a projected gradient of rank {rank} over width {}", self.name, basis.rank(), basis.width(), self.k)),
            WeightGrad::Dense => Err(format!("{}: a dense gradient has no basis", self.name)),
        }
    }

    fn device_bytes(&self, cfg: &ResidentFtConfig) -> u64 {
        match self.read {
            DeviceRead::Stored => self.value(cfg).device_bytes(self.n as u64, self.k as u64),
            DeviceRead::F32 => 4 * self.n as u64 * self.k as u64,
        }
    }
}

/// What the device and host offer, and what else the run already needs (activations, the other parameters).
pub struct ResidentBudget<'a> {
    pub capacity: Capacity,
    pub others: &'a [Demand],
    pub authorized: Authorized,
}

/// Device bytes of the f32 bases of the projected tensors of `specs`: one `[rank, K]` buffer per group of tensors
/// that share a basis, one per ungrouped tensor.
fn basis_bytes(specs: &[ResidentSpec]) -> u64 {
    let mut counted: Vec<&str> = Vec::new();
    let mut bytes = 0;
    for s in specs {
        let WeightGrad::Projected { rank } = s.grad else { continue };
        if let Some(group) = s.basis_group.as_deref() {
            if counted.contains(&group) {
                continue;
            }
            counted.push(group);
        }
        bytes += 4 * u64::from(rank) * u64::from(s.k);
    }
    bytes
}

/// What a projected gradient needs of its build: a resident f32-gradient linear of one device, with a rank the input
/// space holds.
pub fn check_projected(cfg: &ResidentFtConfig, s: &ResidentSpec, rank: u32) -> Result<(), String> {
    let why = if s.is_table() {
        "a table's gradient is a sparse row accumulation, not a product with an input"
    } else if rank == 0 || rank > s.k {
        "the rank must be between 1 and K"
    } else if !matches!(cfg.rule, Rule::AdamW { .. }) {
        "the optimizer in the basis is AdamW"
    } else if cfg.grad != GradDtype::F32 {
        "the projected gradient is held in f32"
    } else if cfg.window.is_some() {
        "a layer-streamed build reuses gradient lanes of one shape"
    } else if is_sharded(cfg) {
        "a parameter-sharded build reduces dense layer gradients"
    } else {
        return Ok(());
    };
    Err(format!("{}: a projected gradient (rank {rank}, K {}) is refused: {why}", s.name, s.k))
}

#[cfg(not(target_arch = "wasm32"))]
fn is_sharded(cfg: &ResidentFtConfig) -> bool {
    cfg.shard.is_some()
}

#[cfg(target_arch = "wasm32")]
fn is_sharded(_: &ResidentFtConfig) -> bool {
    false
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

/// Which device weight slot and which gradient lane every tensor of a layer-streamed build uses.
///
/// Tensors are pooled by `(n, k, j)`, `j` counting the tensors of one shape inside a layer, so a model with
/// several equal-shaped linears per layer (key and value projections) keeps them apart. A pool owns
/// `min(window, layers holding the shape)` slots, handed out round-robin in layer order, and one gradient lane: a
/// layer's gradients are consumed before the next layer's backward starts. A table owns one slot and one lane of its
/// own: it stays resident and its gradient accumulates over the whole backward.
struct Pools {
    slot_of: Vec<usize>,
    /// The tensor whose shape each slot has.
    slot_rep: Vec<usize>,
    lane_of: Vec<usize>,
    lane_rep: Vec<usize>,
}

fn plan_pools(specs: &[ResidentSpec], window: u32) -> Pools {
    let window = window.max(1) as usize;
    let by_layer = layers_of(specs);
    struct Pool {
        lane: usize,
        slots: Vec<usize>,
        layers: usize,
    }
    let mut pools: BTreeMap<(u32, u32, bool, usize), Pool> = BTreeMap::new();
    let mut out = Pools { slot_of: vec![0; specs.len()], slot_rep: Vec::new(), lane_of: vec![0; specs.len()], lane_rep: Vec::new() };
    for tensors in by_layer.values() {
        let mut seen: BTreeMap<(u32, u32, bool), usize> = BTreeMap::new();
        for &i in tensors {
            // A widened copy and a stored one never share a slot.
            let shape = (specs[i].n, specs[i].k, specs[i].read == DeviceRead::F32);
            let j = seen.entry(shape).or_insert(0);
            let pool = pools.entry((shape.0, shape.1, shape.2, *j)).or_insert_with(|| {
                out.lane_rep.push(i);
                Pool { lane: out.lane_rep.len() - 1, slots: Vec::new(), layers: 0 }
            });
            *j += 1;
            if pool.slots.len() < window {
                out.slot_rep.push(i);
                pool.slots.push(out.slot_rep.len() - 1);
            }
            out.slot_of[i] = pool.slots[pool.layers % pool.slots.len()];
            out.lane_of[i] = pool.lane;
            pool.layers += 1;
        }
    }
    for (i, _) in specs.iter().enumerate().filter(|(_, s)| s.is_table()) {
        out.slot_rep.push(i);
        out.slot_of[i] = out.slot_rep.len() - 1;
        out.lane_rep.push(i);
        out.lane_of[i] = out.lane_rep.len() - 1;
    }
    out
}

/// The linears of every layer, in specification order (tables belong to no layer).
fn layers_of(specs: &[ResidentSpec]) -> BTreeMap<u32, Vec<usize>> {
    let mut by_layer: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, s) in specs.iter().enumerate() {
        if let Some(layer) = s.layer() {
            by_layer.entry(layer).or_default().push(i);
        }
    }
    by_layer
}

/// The planner categories of the resident weights, gradients, master and optimizer state. The master and the
/// optimizer state are host bytes (the offloaded layout); only the weights and gradients cost device memory. A
/// layer-streamed build keeps its window of weights and one layer of gradients on the device, and the stored values
/// (in the device encoding) on the host.
pub fn demands(cfg: &ResidentFtConfig, specs: &[ResidentSpec]) -> Result<Vec<Demand>, PlanError> {
    let numel: usize = specs.iter().map(ResidentSpec::numel).sum();
    let stored: u64 = specs.iter().map(|s| s.device_bytes(cfg)).sum();
    let bytes = cfg.precision().bytes(numel, cfg.rule.slots().len());
    // A projected tensor keeps no elementwise moments: its host moments are `rows * rank + rows` floats.
    let dense: Vec<&ResidentSpec> = specs.iter().filter(|s| !s.is_projected()).collect();
    let dense_moments = cfg.precision().bytes(dense.iter().map(|s| s.numel()).sum(), cfg.rule.slots().len()).moments;
    let projected_moments: u64 = specs.iter().filter(|s| s.is_projected()).map(|s| 4 * (s.grad_numel() as u64 + s.n as u64)).sum();
    let (weights, grads, stored_on_host) = match cfg.window {
        None => (stored, bytes.grad - specs.iter().filter(|s| s.is_projected()).map(|s| cfg.grad.bytes(s.numel()) - cfg.grad.bytes(s.grad_numel())).sum::<u64>() + basis_bytes(specs), 0),
        Some(w) => {
            let pools = plan_pools(specs, w.layers);
            let resident: u64 = pools.slot_rep.iter().map(|&i| specs[i].device_bytes(cfg)).sum();
            let lanes: u64 = pools.lane_rep.iter().map(|&i| cfg.grad.bytes(specs[i].numel())).sum();
            (resident, lanes, stored)
        }
    };
    // Parameter-sharded: the host holds nothing; the card holds this rank's slices (an f32 master, two f32 moments and
    // a bf16 value: 14 bytes an element) and the staging of the largest unit, twice, besides the window and lanes.
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(group) = &cfg.shard {
        let world = group.collective.world_size().max(1) as u64;
        let largest: u64 = layers_of(specs).values().map(|t| t.iter().map(|&i| specs[i].numel() as u64).sum::<u64>()).chain(specs.iter().filter(|s| s.is_table()).map(|s| s.numel() as u64)).max().unwrap_or(0);
        let label = format!("{:?} weights of a {}-layer window, sharded over {world} ranks", cfg.value, cfg.window.map_or(1, |w| w.layers.max(1)));
        return Ok(vec![
            Demand::fixed(Category::Weights, label, weights),
            Demand::fixed(Category::Grads, format!("{:?} gradients of one layer and the tables", cfg.grad), grads + 8 * largest.div_ceil(world)),
            Demand::fixed(Category::OptimizerState, format!("this rank's slices of the f32 master and AdamW state and the bf16 values (1/{world}), and the staging of one unit, twice"), 14 * (numel as u64).div_ceil(world) + 2 * 2 * largest),
        ]);
    }
    let manifest: Vec<(String, usize)> = dense.iter().map(|s| (s.name.clone(), s.numel())).collect();
    let ladder = paramstore::precision::optimizer_state_ladder(&manifest, cfg.rule.slots().len(), 256);
    let requested = ladder.iter().position(|(f, _)| *f == cfg.state).map(|i| ladder[i].1).unwrap_or(dense_moments);
    // An Adafactor run keeps row and column statistics (`n + k` floats a matrix) instead of elementwise moments.
    let factored: u64 = if matches!(cfg.rule, Rule::Adafactor { .. }) { specs.iter().map(|s| 4 * (s.n as u64 + s.k as u64)).sum() } else { 0 };
    let tables = if specs.iter().any(ResidentSpec::is_table) { " and bf16 tables" } else { "" };
    let label = match cfg.window {
        None => format!("resident {:?} weights{tables}", cfg.value),
        Some(w) => format!("{:?} weights of a {}-layer window{tables}", cfg.value, w.layers.max(1)),
    };
    let grad_label = match cfg.window {
        None => format!("{:?} gradients", cfg.grad),
        Some(_) => format!("{:?} gradients of one layer{tables}", cfg.grad),
    };
    Ok(vec![
        Demand::fixed(Category::Weights, label, weights),
        Demand::fixed(Category::Grads, grad_label, grads),
        Demand {
            category: Category::OptimizerState,
            variants: vec![Variant::new(Lever::Base, format!("{:?} master + {:?} state on the host", cfg.master, cfg.state), 0, bytes.master + requested + factored + projected_moments + stored_on_host)],
        },
    ])
}

/// Refuse, before anything is allocated, a configuration the planner cannot fit.
pub fn check_fits(cfg: &ResidentFtConfig, specs: &[ResidentSpec], budget: &ResidentBudget<'_>) -> Result<memplan::PlanReport, String> {
    let mut all = demands(cfg, specs).map_err(|e| e.to_string())?;
    all.extend_from_slice(budget.others);
    memplan::plan(&all, budget.capacity, &budget.authorized).map_err(|e| format!("resident full fine-tune does not fit: {e}"))
}

/// Elements of a bf16 gradient unpacked per parallel work item.
const GRAD_UNPACK_CHUNK: usize = 1 << 16;

/// Initial values read from a [`TensorSource`] as the master's and the first stored value's source: each tile is
/// decoded from exactly the elements it covers ([`TensorSource::with_tensor_range`]), so the host holds the tile
/// being read and nothing else, and every element of the source is decoded once per pass over it.
struct SourceTiles<'a> {
    src: &'a dyn TensorSource,
    names: Vec<&'a str>,
    /// Added to the tensor index the caller passes (an export of one tensor starts at 0).
    base: usize,
}

impl<'a> SourceTiles<'a> {
    fn new(src: &'a dyn TensorSource, names: Vec<&'a str>, base: usize) -> Self {
        SourceTiles { src, names, base }
    }
}

impl ParamTiles for SourceTiles<'_> {
    fn read_value(&mut self, tensor: usize, start: usize, out: &mut [f32]) -> io::Result<()> {
        let name = self.names[self.base + tensor];
        if !checkpoint::read_range_into(self.src, name, start, out) {
            return Err(invalid(format!("initial values: tensor '{name}' range {start}..{} is not in the source", start + out.len())));
        }
        Ok(())
    }
    fn write_value(&mut self, tensor: usize, _: usize, _: &[f32], _: Rounding) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, format!("tensor {tensor}: the initial values are read-only")))
    }
    fn read_grad(&mut self, tensor: usize, _: usize, _: &mut [f32]) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, format!("tensor {tensor}: the initial values carry no gradient")))
    }
}

/// [`SourceTiles`] for a tensor upload that also seeds the tensor's master copy from every tile it reads.
struct SeedingTiles<'a, 's> {
    source: SourceTiles<'a>,
    seed: Option<&'s mut TrainState>,
    /// The tensor's index in the optimizer state.
    tensor: usize,
}

impl ParamTiles for SeedingTiles<'_, '_> {
    fn read_value(&mut self, _: usize, start: usize, out: &mut [f32]) -> io::Result<()> {
        self.source.read_value(0, start, out)?;
        match &mut self.seed {
            Some(state) => state.init_master_tile(self.tensor, start, out),
            None => Ok(()),
        }
    }
    fn write_value(&mut self, tensor: usize, start: usize, vals: &[f32], rnd: Rounding) -> io::Result<()> {
        self.source.write_value(tensor, start, vals, rnd)
    }
    fn read_grad(&mut self, tensor: usize, start: usize, out: &mut [f32]) -> io::Result<()> {
        self.source.read_grad(tensor, start, out)
    }
}

/// One basis the projected tensors of a group form their gradients in: the host copy (what a checkpoint records and
/// the update multiplies out) and its device buffer, allocated with the build so the recorded backward binds it once
/// and a refresh rewrites its contents in place.
struct BasisGroup {
    members: Vec<usize>,
    rank: u32,
    width: u32,
    host: Option<Basis>,
    device: DeviceBasis,
}

/// The bases of a build: one per group of projected tensors that read one input, one per ungrouped projected tensor.
struct BasisBook {
    groups: Vec<BasisGroup>,
    /// Per tensor, the group whose basis its gradient is formed in; `None` for a dense tensor.
    of: Vec<Option<usize>>,
}

impl BasisBook {
    /// The groups of `specs`, their device buffers allocated and empty: a basis is installed after the weights
    /// exist ([`ResidentFullFt::set_basis`]).
    fn new(ops: &dyn DeviceIo, specs: &[ResidentSpec]) -> Result<BasisBook, String> {
        let mut groups: Vec<BasisGroup> = Vec::new();
        let mut of = vec![None; specs.len()];
        for (i, s) in specs.iter().enumerate() {
            let WeightGrad::Projected { rank } = s.grad else { continue };
            let named = s.basis_group.as_ref().and_then(|label| groups.iter().position(|g| specs[g.members[0]].basis_group.as_ref() == Some(label)));
            let group = match named {
                Some(g) if (groups[g].rank, groups[g].width) == (rank, s.k) => g,
                Some(g) => {
                    let first = &specs[groups[g].members[0]];
                    return Err(format!("{}: shares a basis with {} but has rank {rank} over width {} where it has rank {} over width {}", s.name, first.name, s.k, groups[g].rank, groups[g].width));
                }
                None => {
                    groups.push(BasisGroup { members: Vec::new(), rank, width: s.k, host: None, device: DeviceBasis::empty(ops.gpu(), rank, s.k) });
                    groups.len() - 1
                }
            };
            groups[group].members.push(i);
            of[i] = Some(group);
        }
        Ok(BasisBook { groups, of })
    }

    fn group(&self, tensor: usize) -> Option<&BasisGroup> {
        self.of[tensor].map(|g| &self.groups[g])
    }

    fn host(&self, tensor: usize) -> Option<&Basis> {
        self.group(tensor).and_then(|g| g.host.as_ref())
    }

    /// Install `basis` as the one of `tensor`'s group, host copy and device buffer.
    fn install(&mut self, gpu: &Gpu, tensor: usize, basis: &Basis) {
        let g = self.of[tensor].expect("a projected tensor has a group");
        self.groups[g].device.load(gpu, basis);
        self.groups[g].host = Some(basis.clone());
    }
}

/// One projected tensor of a build, as a run reports its gradient representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedTensor {
    pub name: String,
    pub rank: u32,
    /// The width of the input the tensor contracts over, the most its rank can be.
    pub width: u32,
    /// The index of the first tensor that forms its gradient in the same basis: tensors reading one input share it.
    pub basis_group: usize,
}

/// The Frobenius norm of a projected tensor's first moment (0 for a tensor with none).
fn projected_norm(moments: Option<&ProjectedMoments>) -> f64 {
    moments.map_or(0.0, |m| m.m.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt())
}

/// What a basis refresh did to the optimizer state of its tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BasisRefresh {
    /// The fraction of the first moment's norm that survived the move to the new basis: 1 when the new basis spans
    /// the old one, 0 for an orthogonal one or a reset. The measurement a refresh interval is chosen from.
    pub retained_momentum: f64,
}

/// Where the host time of the update went, accumulated over the steps of a run: reading gradients off the device, encoding
/// the new stored values, writing them to the device, and the whole update (which contains the rest: the master and state
/// tiles and the arithmetic). The profile a run is judged against the transfer ceiling by.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostTimes {
    pub grad_read: std::time::Duration,
    pub value_encode: std::time::Duration,
    pub value_write: std::time::Duration,
    pub update: std::time::Duration,
    pub steps: u32,
}

impl HostTimes {
    fn add(&mut self, o: &HostTimes) {
        self.grad_read += o.grad_read;
        self.value_encode += o.value_encode;
        self.value_write += o.value_write;
        self.update += o.update;
        self.steps += o.steps;
    }
}

/// The device end of [`ParamTiles`]: values decode from (and re-encode into) the resident weights, gradients
/// read from the accumulating device buffers.
struct DeviceTiles<'a> {
    ops: &'a dyn DeviceIo,
    /// The stored values of a layer-streamed build, on the host; `None` reads and writes the resident weights.
    host: Option<HostValues<'a>>,
    weights: &'a [Weight],
    grads: &'a [DeviceBuffer],
    descs: &'a [TensorDescriptor],
    specs: &'a [ResidentSpec],
    /// The bases the projected tensors' gradients are formed in: what the update multiplies out and a checkpoint
    /// records.
    bases: &'a mut BasisBook,
    registry: &'a CodecRegistry,
    grad_dtype: GradDtype,
    /// The words of a bf16 gradient tile as read off the device, before they are unpacked: warm scratch reused by
    /// every tile.
    grad_words: Vec<f32>,
    /// The stored value of the last tensor decoded on the host (read whole: only an export, a commit or a tensor
    /// without a master reads values off the device).
    value_cache: Option<(usize, Vec<u8>, Vec<Vec<u8>>)>,
    enc: TileBuf,
    times: HostTimes,
}

/// The host copy of the stored values of a layer-streamed build, with the version of each tensor (bumped by every
/// write, so a device slot knows whether it still holds the current value).
struct HostValues<'a> {
    store: &'a mut EncodedValues<MemBacking>,
    versions: &'a mut [u64],
}

fn buffers(w: &Weight) -> (&DeviceBuffer, Option<&DeviceBuffer>) {
    match w {
        Weight::F32 { w, .. } | Weight::BF16 { w, .. } | Weight::F16 { w, .. } => (w, None),
        Weight::I8 { w, s, .. } | Weight::NF4 { w, s, .. } | Weight::FP8 { w, s, .. } | Weight::Q4 { w, s, .. } | Weight::Micro { w, s, .. } => (w, Some(s)),
        Weight::KQuant { w, .. } | Weight::Cq { w, .. } => (w, None),
    }
}

impl DeviceTiles<'_> {
    fn gpu(&self) -> &Gpu {
        self.ops.gpu()
    }

    /// Payload bytes and scale sidecar bytes of tensor `ti`, as the descriptor's codec stores them.
    fn load_value(&mut self, ti: usize) -> &(usize, Vec<u8>, Vec<Vec<u8>>) {
        if self.value_cache.as_ref().map(|c| c.0) != Some(ti) {
            let d = &self.descs[ti];
            let (payload, scales) = buffers(&self.weights[ti]);
            let words = self.gpu().read(payload, (d.payload_bytes() as usize).div_ceil(4));
            let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
            bytes.truncate(d.payload_bytes() as usize);
            let sidecars = match scales {
                Some(buf) => {
                    let level = &d.encoding.scales[0];
                    let floats = self.gpu().read(buf, d.scale_numel(0) as usize);
                    let bytes = if level.format == FloatFormat::Bf16 {
                        floats.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()
                    } else {
                        floats.iter().flat_map(|v| v.to_le_bytes()).collect()
                    };
                    vec![bytes]
                }
                None => Vec::new(),
            };
            self.value_cache = Some((ti, bytes, sidecars));
        }
        self.value_cache.as_ref().expect("filled above")
    }
}

impl ParamTiles for DeviceTiles<'_> {
    fn read_value(&mut self, ti: usize, start: usize, out: &mut [f32]) -> io::Result<()> {
        if let Some(host) = &mut self.host {
            return host.store.read(ti, start, out);
        }
        let d = self.descs[ti].clone();
        let e = start as u64..(start + out.len()) as u64;
        let pr = d.payload_range(&e);
        let registry = self.registry;
        let (_, payload, scales) = self.load_value(ti);
        let slices: Vec<&[u8]> = scales
            .iter()
            .enumerate()
            .map(|(l, s)| {
                let w = d.encoding.scales[l].format.bits() as usize / 8;
                let r = d.scale_range(l, &e);
                &s[r.start as usize * w..r.end as usize * w]
            })
            .collect();
        let tile = Tile { elems: e, payload: &payload[pr.start as usize..pr.end as usize], scales: slices };
        let mut dec = Vec::with_capacity(out.len());
        registry.decoder(&d.encoding).map_err(invalid)?.decode_tile(&d, &tile, &mut dec).map_err(invalid)?;
        out.copy_from_slice(&dec);
        Ok(())
    }

    fn write_value(&mut self, ti: usize, start: usize, vals: &[f32], _rnd: Rounding) -> io::Result<()> {
        // The stored value is the nearest quantization of the master; the optimizer's stochastic request is for
        // the state it keeps beside it.
        if let Some(host) = &mut self.host {
            let t0 = std::time::Instant::now();
            host.store.write(ti, start, vals)?;
            host.versions[ti] += 1;
            self.times.value_encode += t0.elapsed();
            return Ok(());
        }
        let d = &self.descs[ti];
        let e = start as u64..(start + vals.len()) as u64;
        let t0 = std::time::Instant::now();
        self.registry.encoder(&d.encoding).map_err(invalid)?.encode_tile(d, &e, vals, &checkpoint::packed::EncodeCtx::default(), &mut self.enc).map_err(invalid)?;
        let t1 = std::time::Instant::now();
        let tile = Tile { elems: e, payload: &self.enc.payload, scales: self.enc.scales.iter().map(|s| s.as_slice()).collect() };
        rewrite_tile(self.ops, &self.weights[ti], d, &tile).map_err(invalid)?;
        self.times.value_encode += t1 - t0;
        self.times.value_write += t1.elapsed();
        if self.value_cache.as_ref().is_some_and(|c| c.0 == ti) {
            self.value_cache = None;
        }
        Ok(())
    }

    fn read_grad(&mut self, ti: usize, start: usize, out: &mut [f32]) -> io::Result<()> {
        let t0 = std::time::Instant::now();
        match self.grad_dtype {
            GradDtype::F32 => self.ops.read_range_into(&self.grads[ti], start as u64, out),
            GradDtype::Bf16 => {
                // Two bf16 values to a word: a tile starts on a word (the tiles are even) and ends on one (every
                // tensor has an even element count).
                debug_assert!(start.is_multiple_of(2) && out.len().is_multiple_of(2), "a bf16 gradient tile is whole words");
                self.grad_words.resize(out.len() / 2, 0.0);
                self.ops.read_range_into(&self.grads[ti], (start / 2) as u64, &mut self.grad_words);
                let words = &self.grad_words;
                backend_cpu::par::chunks_mut(out, GRAD_UNPACK_CHUNK, |c, dst| {
                    for (pair, word) in dst.as_chunks_mut::<2>().0.iter_mut().zip(&words[c * GRAD_UNPACK_CHUNK / 2..]) {
                        let bits = word.to_bits();
                        *pair = [f32::from_bits(bits << 16), f32::from_bits(bits & 0xffff_0000)];
                    }
                });
            }
        }
        self.times.grad_read += t0.elapsed();
        Ok(())
    }

    fn write_grad(&mut self, ti: usize, _: usize, _: &[f32]) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, format!("tensor {ti}: gradients are produced on the device by Ops::weight_grad")))
    }

    fn apply_projection(&mut self, ti: usize, first: usize, w: &mut [f32], u: &[f32], scale: f32) -> io::Result<()> {
        let basis = self.bases.host(ti).ok_or_else(|| invalid(format!("{}: no basis installed (set_basis) for the projected update", self.specs[ti].name)))?;
        basis.apply_range(w, first, u, scale);
        Ok(())
    }

    fn projection_bytes(&self, ti: usize) -> Option<Vec<u8>> {
        self.bases.host(ti).map(Basis::to_bytes)
    }

    fn restore_projection(&mut self, ti: usize, bytes: &[u8]) -> io::Result<()> {
        let basis = Basis::from_bytes(bytes).map_err(|e| invalid(format!("{}: {e}", self.specs[ti].name)))?;
        self.specs[ti].check_basis(&basis).map_err(invalid)?;
        self.bases.install(self.ops.gpu(), ti, &basis);
        Ok(())
    }
}

/// The [`ParamTiles`] of the build `$self` is: stored values from the host copy when layer-streamed, from the resident
/// weights otherwise. A macro so the borrow covers only the fields it names (the optimizer state stays free).
macro_rules! tiles {
    ($self:ident, $ops:expr) => {
        DeviceTiles {
            ops: $ops,
            host: $self.window.as_mut().map(|w| HostValues { store: &mut w.host, versions: &mut w.versions }),
            weights: &$self.weights,
            grads: &$self.grads,
            descs: &$self.descs,
            specs: &$self.specs,
            bases: &mut $self.bases,
            registry: &$self.registry,
            grad_dtype: $self.cfg.grad,
            grad_words: Vec::new(),
            value_cache: None,
            enc: TileBuf::default(),
            times: HostTimes::default(),
        }
    };
}

/// What an export of a resident build wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentExport {
    /// The streamed linears: tensors, payload bytes and the host staging the export used.
    pub linears: ExportReport,
    /// Bytes of the whole file's tensors (linears in the chosen encoding, the remainder in fp32).
    pub bytes: u64,
}

/// The trainable linears and tables of a model, resident on the device in a low-precision encoding with a master copy
/// and optimizer state off it.
///
/// **Ordering.** This state reads gradients and rewrites weights through the `Ops` handle every method takes. A model
/// that records its forward and backward on another handle of the same device must send that handle's recorded work
/// to the device (`Gpu::flush`) before each call that touches device data: a handle may hold recorded work back until
/// it flushes, so a gradient read could otherwise run before the backward producing it, and a rewritten weight could
/// overtake a forward still waiting to read the old one. [`adamw_step`] does it through
/// [`ResidentBackward::flush_backward`]; a model calling in directly (loading a layer, reading a master) flushes first.
pub struct ResidentFullFt {
    cfg: ResidentFtConfig,
    specs: Vec<ResidentSpec>,
    descs: Vec<TensorDescriptor>,
    /// Tensor `i`'s device weight: its own when resident, a handle to its slot's weight when layer-streamed.
    weights: Vec<Weight>,
    /// Tensor `i`'s gradient buffer: its own when resident, its lane's when layer-streamed.
    grads: Vec<DeviceBuffer>,
    state: TrainState,
    registry: CodecRegistry,
    norm: DeviceGradNorm,
    tile: usize,
    times: HostTimes,
    /// Device bytes of the weights this build holds (every layer, or the window's slots).
    weight_bytes: u64,
    window: Option<WindowState>,
    /// Per tensor, the gradient of the visits of its layer finished so far in the open pass, when the backward visits
    /// a layer more than once ([`Self::carry_layer`]); `None` for a tensor with nothing carried.
    carry: Vec<Option<Vec<f32>>>,
    /// Per tensor, the basis its projected gradient is formed in ([`ResidentSpec::projected`]); `None` for a dense
    /// tensor, and for a projected one until [`Self::set_basis`].
    bases: BasisBook,
    /// The device the basis buffers live on: a basis is written to them between steps.
    gpu: Gpu,
    /// Parameter sharding ([`ResidentFtConfig::shard`]): this rank's slices of every unit and the group, in place of
    /// the host copy of the stored values and the whole-model optimizer state.
    #[cfg(not(target_arch = "wasm32"))]
    sharded: Option<crate::resident_shard::ShardedLayers>,
}

/// What a layer-streamed build holds besides the shared fields: the host copy of the stored values, the device slots
/// and gradient lanes, and the backward pass in progress.
struct WindowState {
    host: EncodedValues<MemBacking>,
    /// Bumped by every write of a tensor's stored value; a slot holding an older version is stale.
    versions: Vec<u64>,
    by_layer: BTreeMap<u32, Vec<usize>>,
    slot_of: Vec<usize>,
    slot_weights: Vec<Weight>,
    /// The `(tensor, version)` each slot's device weight holds.
    slot_holds: Vec<Option<(usize, u64)>>,
    lane_buffers: Vec<DeviceBuffer>,
    pass: Option<PassState>,
}

struct PassState {
    pass: StreamPass,
    /// Sum of squares of each tensor's gradient, once measured.
    tensor_sum: Vec<Option<f64>>,
    updated: Vec<bool>,
    running: f64,
    min_multiplier: f32,
    step: u32,
    /// The layer (its tensors) of a parameter-sharded build whose reduction was issued and not yet read: its norm and
    /// update wait for the next layer's finish or the end of the pass, so the reduction runs under the next layer's
    /// backward instead of holding the host (and with it every later launch) until it completes.
    reduced: Option<Vec<usize>>,
}

impl ResidentFullFt {
    /// Check the plan, then upload every weight from `src` in the resident encoding (one tile of host staging
    /// per tensor at a time) and seed the master copies from the same f32 values. Nothing is allocated when the
    /// planner refuses.
    pub fn new(ops: &dyn DeviceIo, cfg: ResidentFtConfig, specs: Vec<ResidentSpec>, src: &dyn TensorSource, budget: &ResidentBudget<'_>) -> Result<ResidentFullFt, String> {
        match (cfg.value, cfg.master) {
            (ResidentValue::F32, MasterPolicy::None) => {}
            (ResidentValue::F32, master) => return Err(format!("a resident f32 weight is its own master; a {master:?} master copy would only duplicate it")),
            (_, MasterPolicy::None) => {
                return Err("a resident bf16/fp8 weight needs a master copy (master: f32 or bf16); without one, updates below the value's spacing are lost".into())
            }
            _ => {}
        }
        for s in &specs {
            let value = s.value(&cfg);
            if s.read == DeviceRead::F32 {
                if s.is_table() || cfg.window.is_none() {
                    return Err(format!("{}: a device copy widened to f32 is a layer-streamed linear's (it is rewritten as its layer loads); a table or a build without a window holds its stored encoding", s.name));
                }
                #[cfg(not(target_arch = "wasm32"))]
                if cfg.shard.is_some() {
                    return Err(format!("{}: a parameter-sharded build gathers its slots in the stored encoding; a device copy widened to f32 is not sharded", s.name));
                }
            }
            if !s.k.is_multiple_of(value.k_multiple()) {
                return Err(format!("{}: K = {} must be a multiple of {} for {:?} weights", s.name, s.k, value.k_multiple(), value));
            }
            if cfg.grad == GradDtype::Bf16 && !s.k.is_multiple_of(2) {
                return Err(format!("{}: a bf16 gradient needs an even K (got {})", s.name, s.k));
            }
            if let WeightGrad::Projected { rank } = s.grad {
                check_projected(&cfg, s, rank)?;
            }
            // Every kernel binds a tensor's weight and its gradient as one buffer each.
            let binding = ops.gpu().max_storage_binding_bytes();
            let (value_bytes, grad_bytes) = (s.device_bytes(&cfg), cfg.grad.bytes(s.grad_numel()));
            if value_bytes.max(grad_bytes) > binding {
                return Err(format!(
                    "{}: its {value_bytes}-byte {value:?} value or {grad_bytes}-byte {:?} gradient exceeds the device's {binding}-byte storage binding{}",
                    s.name,
                    cfg.grad,
                    if cfg.grad == GradDtype::F32 { " (a bf16 gradient halves it)" } else { "" }
                ));
            }
        }
        check_fits(&cfg, &specs, budget)?;
        let descs: Vec<TensorDescriptor> = specs.iter().map(|s| TensorDescriptor::new(s.name.clone(), vec![s.n as u64, s.k as u64], s.value(&cfg).encoding())).collect();
        let registry = CodecRegistry::reference();
        for d in &descs {
            d.validate()?;
        }
        // A tile every tensor can be written in: whole scale bands for FP8, whole payload words for all.
        let tile = descs.iter().fold(aligned_tile(&descs, cfg.tile_elems.max(1)) as u64, |t, _| t);
        let tile = lcm(tile, 4) as usize;
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        let mut sink = DeviceWeightSink::new(ops);
        // Each tile of the initial values is decoded from the source once per use: `seed` additionally feeds it to the
        // master copy, so the pass that uploads a tensor is the pass that seeds its master.
        let mut upload = |ti: usize, seed: Option<&mut TrainState>| -> Result<Weight, String> {
            let d = &descs[ti];
            let mut init = SeedingTiles { source: SourceTiles::new(src, names.clone(), ti), seed, tensor: ti };
            export_values(&mut init, std::slice::from_ref(d), &registry, &mut sink, tile).map_err(|e| e.to_string())?;
            sink.take_weight().ok_or_else(|| format!("{}: the upload produced no weight", d.name))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let sharding = cfg.shard.clone();
        #[cfg(target_arch = "wasm32")]
        let sharding: Option<()> = None;
        #[cfg(not(target_arch = "wasm32"))]
        if sharding.is_some() {
            crate::resident_shard::check_config(&cfg)?;
        }
        // A parameter-sharded build keeps its state in its slices: the whole-model state is empty.
        let manifest: Vec<(String, usize)> = if sharding.is_some() { Vec::new() } else { specs.iter().map(|s| (s.name.clone(), s.numel())).collect() };
        let state_clock = std::time::Instant::now();
        let mut state = TrainState::create(TrainStateConfig {
            manifest,
            policy: PrecisionPolicy::uniform(cfg.precision()),
            rule: cfg.rule,
            seed: cfg.seed,
            tile_elems: tile,
            state_dir: cfg.state_dir.clone(),
            row_len: specs.iter().map(|s| (s.name.clone(), s.k as usize)).collect(),
            projected: specs.iter().filter_map(|s| match s.grad {
                WeightGrad::Projected { rank } => Some((s.name.clone(), ProjectedShape { rows: s.n as usize, rank: rank as usize })),
                WeightGrad::Dense => None,
            }).collect(),
        })
        .map_err(|e| e.to_string())?;
        gpu_core::profile::stage_time("resident build: allocate and fault in the master and optimizer state", state_clock);
        let upload_clock = std::time::Instant::now();
        let gpu = ops.gpu();
        let grad_words = |s: &ResidentSpec| {
            let elems = s.grad_numel() as u64;
            if cfg.grad == GradDtype::Bf16 {
                elems / 2
            } else {
                elems
            }
        };
        let norm = DeviceGradNorm::new(gpu)?;
        let (weights, grads, window, weight_bytes) = match cfg.window {
            None => {
                let weights = (0..specs.len()).map(|ti| upload(ti, Some(&mut state))).collect::<Result<Vec<_>, _>>()?;
                let grads = specs.iter().map(|s| gpu.storage(grad_words(s))).collect::<Vec<DeviceBuffer>>();
                let bytes = specs.iter().map(|s| s.device_bytes(&cfg)).sum();
                (weights, grads, None, bytes)
            }
            Some(w) => {
                let pools = plan_pools(&specs, w.layers);
                // A parameter-sharded build holds no host copy: each rank reads only its slices, below.
                let host_descs: Vec<TensorDescriptor> = if sharding.is_some() { Vec::new() } else { descs.clone() };
                let mut host = EncodedValues::new(host_descs.clone(), CodecRegistry::reference(), MemBacking::zeroed(EncodedValues::<MemBacking>::required_bytes(&host_descs)), tile).map_err(|e| e.to_string())?;
                let mut initial = SourceTiles::new(src, names.clone(), 0);
                let mut values = vec![0f32; tile];
                for (ti, d) in host_descs.iter().enumerate() {
                    let numel = d.numel() as usize;
                    for start in (0..numel).step_by(tile) {
                        let n = tile.min(numel - start);
                        initial.read_value(ti, start, &mut values[..n]).map_err(|e| e.to_string())?;
                        state.init_master_tile(ti, start, &values[..n]).map_err(|e| e.to_string())?;
                        host.write(ti, start, &values[..n]).map_err(|e| e.to_string())?;
                    }
                }
                // A widened slot is plain f32 storage, written as each layer loads.
                let slot_weights = pools
                    .slot_rep
                    .iter()
                    .map(|&ti| match specs[ti].read {
                        DeviceRead::Stored => upload(ti, None),
                        DeviceRead::F32 => Ok(Weight::dense_f32(gpu.storage(specs[ti].numel() as u64), specs[ti].n, specs[ti].k)),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let lane_buffers: Vec<DeviceBuffer> = pools.lane_rep.iter().map(|&ti| gpu.storage(grad_words(&specs[ti]))).collect();
                let weights = pools.slot_of.iter().map(|&s| slot_weights[s].clone()).collect();
                let grads = pools.lane_of.iter().map(|&l| lane_buffers[l].clone()).collect::<Vec<DeviceBuffer>>();
                let bytes = pools.slot_rep.iter().map(|&ti| specs[ti].device_bytes(&cfg)).sum();
                // The tables were uploaded into their own slots above: those hold the current values.
                let slot_holds = (0..slot_weights.len()).map(|slot| Some(pools.slot_rep[slot]).filter(|&ti| specs[ti].is_table()).map(|ti| (ti, 0))).collect();
                let window = WindowState {
                    host,
                    versions: vec![0; specs.len()],
                    by_layer: layers_of(&specs),
                    slot_of: pools.slot_of,
                    slot_holds,
                    slot_weights,
                    lane_buffers,
                    pass: None,
                };
                (weights, grads, Some(window), bytes)
            }
        };
        gpu_core::profile::stage_time("resident build: read the base once, seed the master, encode and upload the weights", upload_clock);
        let carry = vec![None; specs.len()];
        #[cfg(not(target_arch = "wasm32"))]
        let sharded = match &sharding {
            Some(group) => Some(crate::resident_shard::ShardedLayers::new(group.clone(), &specs, &weights, &grads, src, gpu)?),
            None => None,
        };
        let bases = BasisBook::new(ops, &specs)?;
        let mut ft = ResidentFullFt {
            cfg,
            specs,
            descs,
            weights,
            grads,
            state,
            registry,
            norm,
            tile,
            times: HostTimes::default(),
            weight_bytes,
            window,
            carry,
            bases,
            gpu: ops.gpu().share(),
            #[cfg(not(target_arch = "wasm32"))]
            sharded,
        };
        // A sharded build's tables come from the group's slices (the forward reads them without asking to load).
        #[cfg(not(target_arch = "wasm32"))]
        if ft.sharded.is_some() {
            if let Some(w) = &mut ft.window {
                w.slot_holds.iter_mut().for_each(|h| *h = None);
            }
            let tables = ft.tables();
            ft.load_tensors(ops, &tables).map_err(|e| e.to_string())?;
        }
        Ok(ft)
    }

    pub fn specs(&self) -> &[ResidentSpec] {
        &self.specs
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.specs.iter().position(|s| s.name == name)
    }

    /// The resident weight of tensor `i`, for the forward and `dX` products.
    pub fn weight(&self, i: usize) -> &Weight {
        &self.weights[i]
    }

    /// The packed bf16 words of table `i` (two values a word, low half first), for a model that reads its tables as
    /// raw bf16 rows.
    pub fn table_words(&self, i: usize) -> &DeviceBuffer {
        match &self.weights[i] {
            Weight::BF16 { w, .. } if self.specs[i].is_table() => w,
            other => panic!("{}: not a table (a {:?} weight)", self.specs[i].name, other.dtype()),
        }
    }

    pub fn grad_buffer(&self, i: usize) -> &DeviceBuffer {
        &self.grads[i]
    }

    /// Tensor `i`'s accumulated gradient as host f32, decoded from bf16 where it is stored so.
    pub fn read_grad(&self, gpu: &Gpu, i: usize) -> Vec<f32> {
        let numel = self.specs[i].grad_numel();
        match self.cfg.grad {
            GradDtype::F32 => gpu.read(&self.grads[i], numel),
            GradDtype::Bf16 => gpu.read(&self.grads[i], numel.div_ceil(2)).iter().flat_map(|w| [f32::from_bits(w.to_bits() << 16), f32::from_bits(w.to_bits() & 0xFFFF_0000)]).take(numel).collect(),
        }
    }

    /// Every resident tensor's gradient buffer with its name, element count and element type, for a data-parallel
    /// reduction that sums them where they live. A layer-streamed build reuses a few lanes of gradient buffers across
    /// the layers, so at a step's end most gradients are gone from the device: that build refuses by name.
    pub fn device_grads(&self) -> Result<Vec<(String, DeviceBuffer, u64, gpu_core::CollectiveDtype)>, String> {
        if self.window.is_some() {
            return Err("a layer-streamed resident fine-tune reuses its gradient buffers across layers, so they are not on the device together at the end of a step".into());
        }
        let dtype = match self.cfg.grad {
            GradDtype::F32 => gpu_core::CollectiveDtype::F32,
            GradDtype::Bf16 => gpu_core::CollectiveDtype::Bf16,
        };
        Ok(self.specs.iter().zip(&self.grads).map(|(spec, g)| (spec.name.clone(), g.clone(), spec.grad_numel() as u64, dtype)).collect())
    }

    pub fn grad_dtype(&self) -> GradDtype {
        self.cfg.grad
    }

    /// The host tile (elements) every update and export of this state runs in.
    pub fn tile_elems(&self) -> usize {
        self.tile
    }

    /// Record tensor `i`'s weight gradient for `m` rows into its accumulating buffer: `dW += dY^T X` for a dense
    /// tensor, `S += dY^T (X Q)` for a projected one ([`ResidentSpec::projected`]). A projected product reads its
    /// group's basis from a device buffer the build allocated, so a backward recorded once stays valid when a refresh
    /// rewrites the basis; the gradient it forms is meaningless until [`Self::set_basis`] has installed one, and an
    /// update ([`Self::step`]) refuses a tensor without one.
    pub fn weight_grad(&self, ops: &Ops, s: &mut Vec<Step>, i: usize, x: &DeviceBuffer, dy: &DeviceBuffer, m: u32) {
        match (&self.specs[i].grad, self.bases.group(i)) {
            (WeightGrad::Projected { .. }, Some(group)) => group.device.accumulate_grad(ops, s, x, dy, m, self.specs[i].n, &self.grads[i]),
            _ => ops.weight_grad(s, &self.weights[i], x, dy, m, &self.grads[i], self.cfg.grad),
        }
    }

    /// Install (or replace, at a refresh) the basis tensor `i`'s projected gradient is formed in, and with it the basis
    /// of every tensor that shares its group ([`ResidentSpec::sharing_basis`]). The basis must be of the group's rank
    /// and K. Zero the gradient (`zero_grads`) when replacing it: a gradient accumulated in the old basis means
    /// nothing in the new one. The device is written between recorded steps: call it between optimizer steps.
    pub fn set_basis(&mut self, i: usize, basis: &Basis) -> Result<(), String> {
        self.specs[i].check_basis(basis)?;
        self.bases.install(&self.gpu, i, basis);
        Ok(())
    }

    /// Whether tensors `a` and `b` form their gradients in one basis ([`ResidentSpec::sharing_basis`]).
    pub fn shares_basis(&self, a: usize, b: usize) -> bool {
        matches!((self.bases.of[a], self.bases.of[b]), (Some(x), Some(y)) if x == y)
    }

    /// What each projected tensor's gradient is formed in: a run's report of its gradient representation. Tensors
    /// that share a basis carry the index of the first of them as their `basis_group`.
    pub fn projection_summary(&self) -> Vec<ProjectedTensor> {
        self.specs
            .iter()
            .enumerate()
            .filter_map(|(i, spec)| match (spec.grad, self.bases.of[i]) {
                (WeightGrad::Projected { rank }, Some(g)) => Some(ProjectedTensor { name: spec.name.clone(), rank, width: spec.k, basis_group: self.bases.groups[g].members[0] }),
                _ => None,
            })
            .collect()
    }

    /// The tensors whose gradients are formed in the same basis as tensor `i`'s, itself included.
    pub fn basis_members(&self, i: usize) -> &[usize] {
        self.bases.group(i).map_or(&[], |g| &g.members)
    }

    /// Carry projected tensor `i` into `new` between steps: its first moment moves through `Q_old^T Q_new` (or is
    /// reset, per `mode`), its second moment is kept, and `new` becomes the basis its gradient is formed in. The
    /// gradient accumulated in the old basis means nothing in the new one: call this after a step, before the next
    /// backward. Every tensor that shares the basis ([`ResidentSpec::sharing_basis`]) moves with it, each carrying its
    /// own moments; the retained momentum is the group's, the norm of all the first moments that survived over the
    /// norm they had.
    pub fn refresh_basis(&mut self, i: usize, new: &Basis, mode: MomentTransport) -> Result<BasisRefresh, String> {
        self.specs[i].check_basis(new)?;
        let name = &self.specs[i].name;
        let old = self.basis(i).ok_or_else(|| format!("{name}: no basis installed (set_basis) to refresh"))?;
        let overlap = old.overlap(new).map_err(|e| format!("{name}: {e}"))?;
        let (mut before_sq, mut kept_sq) = (0f64, 0f64);
        for member in self.basis_members(i).to_vec() {
            let before = projected_norm(self.state.projected_moments(member));
            let kept = self.state.transport_projected(member, &overlap, mode).map_err(|e| e.to_string())? * before;
            (before_sq, kept_sq) = (before_sq + before * before, kept_sq + kept * kept);
        }
        self.bases.install(&self.gpu, i, new);
        let retained_momentum = if mode == MomentTransport::Reset { 0.0 } else if before_sq == 0.0 { 1.0 } else { (kept_sq / before_sq).sqrt() };
        Ok(BasisRefresh { retained_momentum })
    }

    /// [`Self::refresh_basis`] to the basis fitted from `samples` rows of new activations `x` (`[samples, K]`):
    /// deterministic under `fit.seed`.
    pub fn refit_basis(&mut self, i: usize, x: &[f32], samples: usize, fit: &BasisFit, mode: MomentTransport) -> Result<BasisRefresh, String> {
        let basis = Basis::fit(x, samples, self.specs[i].k as usize, fit).map_err(|e| format!("{}: {e}", self.specs[i].name))?;
        self.refresh_basis(i, &basis, mode)
    }

    /// The moments of projected tensor `i`; `None` for a dense tensor.
    pub fn projected_moments(&self, i: usize) -> Option<&ProjectedMoments> {
        self.state.projected_moments(i)
    }

    /// The factor `c` of the projected update (default `sqrt(K / rank)`); set it before the first step.
    pub fn set_projection_scale(&mut self, scale: ProjectionScale) {
        self.state.set_projection_scale(scale);
    }

    /// The basis tensor `i`'s projected gradient is formed in.
    pub fn basis(&self, i: usize) -> Option<&Basis> {
        self.bases.host(i)
    }

    /// Refuse an update while a projected tensor has no basis: its gradient was formed against an empty one and means
    /// nothing, and no tensor may be updated before the one that is missing is found.
    fn require_bases(&self, what: &str) -> io::Result<()> {
        match self.specs.iter().enumerate().find(|(i, s)| s.is_projected() && self.bases.host(*i).is_none()) {
            Some((_, s)) => Err(invalid(format!("{what}: {} holds a projected gradient and has no basis installed (set_basis)", s.name))),
            None => Ok(()),
        }
    }

    /// Refuse a path that updates through the deferred publication (`layered_step`, a deferred `step`) while a tensor
    /// holds a projected gradient: it publishes through a dense host copy and knows no basis.
    fn require_dense_gradients(&self, what: &str) -> io::Result<()> {
        match self.specs.iter().find(|s| s.is_projected()) {
            Some(s) => Err(invalid(format!("{what}: {} holds a projected gradient, which a deferred publication cannot update", s.name))),
            None => Ok(()),
        }
    }

    /// Replace tensor `i`'s accumulated gradient by `data` (f32 values, stored in the state's gradient dtype): what a
    /// pipeline writes back after summing the gradient of a tensor several stages hold.
    pub fn write_grad(&self, ops: &dyn DeviceIo, i: usize, data: &[f32]) {
        match self.cfg.grad {
            GradDtype::F32 => ops.gpu().write_f32(&self.grads[i], data),
            GradDtype::Bf16 => ops.gpu().write(&self.grads[i], &crate::half::pack_bf16(data)),
        }
    }

    /// Zero every gradient: call once before the accumulating backward passes of a step.
    pub fn zero_grads(&self, ops: &dyn DeviceIo) {
        let clears: Vec<&DeviceBuffer> = match &self.window {
            Some(w) => w.lane_buffers.iter().collect(),
            None => self.grads.iter().collect(),
        };
        ops.gpu().submit(&clears, &[]);
        // The backward that accumulates next may be recorded on another handle: the clear must reach the device first.
        ops.gpu().flush();
    }

    /// Device bytes of the weights this build holds: every layer's, or the window's slots.
    pub fn device_weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Whether this build streams its layers through a bounded window.
    pub fn is_layer_streamed(&self) -> bool {
        self.window.is_some()
    }

    /// Per-tensor precision choices and the physical byte totals.
    pub fn report(&self) -> String {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sh) = &self.sharded {
            return sh.report();
        }
        self.state.report()
    }

    pub fn step_count(&self) -> u32 {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sh) = &self.sharded {
            return sh.step;
        }
        self.state.step_count()
    }

    /// Sum the remainder's gradients `grads` (parameters every rank holds whole) over a parameter-sharded build's
    /// group, each rank's weighted by its share of the step.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn reduce_remainder(&self, grads: &crate::DeviceGrads) -> io::Result<()> {
        match &self.sharded {
            Some(sh) => sh.reduce_remainder(grads),
            None => Ok(()),
        }
    }

    /// Whether this build shards its parameters over a group ([`ResidentFtConfig::shard`]).
    pub fn parameter_sharded(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        return self.sharded.is_some();
        #[cfg(target_arch = "wasm32")]
        false
    }

    /// The cause of the first failure of a parameter-sharded build's collective (a lost or stalled peer), `None`
    /// while the group is healthy. Once set, every later gather, reduction and update returns an error at once and
    /// this rank's state is no step's result (some units of the failed step may be updated, others not): the trainer
    /// ends the run as the job's failure and the job restarts from its last commit.
    pub fn collective_failure(&self) -> Option<String> {
        #[cfg(not(target_arch = "wasm32"))]
        return self.sharded.as_ref().and_then(|sh| sh.failure().map(str::to_string));
        #[cfg(target_arch = "wasm32")]
        None
    }

    /// The group a parameter-sharded build reduces over and this rank's place in it.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn shard_group(&self) -> Option<&crate::zero::ShardGroup> {
        self.sharded.as_ref().map(|sh| &sh.group)
    }

    /// This rank's share of the next step's items (`local / total`): every gradient this rank reduces is weighted by
    /// it. Only for a parameter-sharded build.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_shard_weight(&mut self, share: f32) -> Result<(), String> {
        let sh = self.sharded.as_mut().ok_or("this build does not shard its parameters")?;
        sh.scale = share;
        Ok(())
    }

    pub fn seed(&self) -> u64 {
        self.state.seed()
    }

    /// Sum of squares of every gradient, reduced on the device (for the global clip of [`optim::grad_multiplier`]).
    /// Summed per tensor in tensor order, the order a layer-streamed measuring pass reports in.
    pub fn grad_sum_sq(&mut self, ops: &dyn DeviceIo) -> io::Result<f64> {
        self.require_resident("grad_sum_sq")?;
        let items: Vec<NormItem<'_>> = self.grads.iter().zip(&self.specs).map(|(buf, s)| NormItem { buf, numel: s.grad_numel(), dtype: self.cfg.grad }).collect();
        let t0 = std::time::Instant::now();
        let sum = self.norm.sum_sq_each(ops.gpu(), &items).iter().sum();
        self.times.grad_read += t0.elapsed();
        Ok(sum)
    }

    /// Refuse what needs the whole model's master and state on this rank, which a parameter-sharded build does not
    /// hold (its slices are saved per rank and reassembled through `zero::read_logical`).
    fn require_whole_state(&self, what: &str) -> io::Result<()> {
        if self.parameter_sharded() {
            return Err(invalid(format!("{what}: a parameter-sharded build holds only this rank's slices of the master and state")));
        }
        Ok(())
    }

    fn require_resident(&self, what: &str) -> io::Result<()> {
        if self.window.is_some() {
            return Err(invalid(format!("{what}: a layer-streamed build holds no whole-model gradient; use the layer pass API (begin_pass, finish_layer, end_pass)")));
        }
        Ok(())
    }

    /// Host time spent in the updates of this run so far, by phase.
    pub fn host_times(&self) -> HostTimes {
        self.times
    }

    /// One update step over every tensor: the gradients are multiplied by [`optim::grad_multiplier`]
    /// (`extra_scale`, and the global clip when `clip` is set), the master and state are updated tile by tile
    /// and the device weights re-encoded in place. The gradients are zeroed afterwards.
    pub fn step(&mut self, ops: &dyn DeviceIo, lr: f32, clip: Option<f32>, extra_scale: f32) -> io::Result<StepReport> {
        self.require_resident("step")?;
        self.require_bases("step")?;
        if self.cfg.defer_publication {
            self.require_dense_gradients("step")?;
        }
        let mut tiles = tiles!(self, ops);
        let report = self.state.step(&mut tiles, lr, clip, extra_scale)?;
        self.zero_grads(ops);
        Ok(report)
    }

    /// [`Self::step`] with the gradient multiplier already decided, for a trainer whose global clip spans
    /// parameters this state does not hold (it adds its own [`Self::grad_sum_sq`] to theirs).
    pub fn step_scaled(&mut self, ops: &dyn DeviceIo, lr: f32, grad_multiplier: f32) -> io::Result<StepReport> {
        self.require_resident("step_scaled")?;
        self.require_bases("step_scaled")?;
        if self.cfg.defer_publication {
            self.require_dense_gradients("step_scaled")?;
            // Backward order: the last tensor's gradient completes first.
            let n = self.specs.len();
            self.layered_step(ops, lr, grad_multiplier, |step| (0..n).rev().try_for_each(|i| step.update(i)))?;
            return Ok(StepReport { step: self.state.step_count(), grad_multiplier });
        }
        let mut tiles = tiles!(self, ops);
        let t0 = std::time::Instant::now();
        let step = self.state.begin_step();
        for i in 0..self.specs.len() {
            self.state.update_tensor(&mut tiles, i, lr, grad_multiplier)?;
        }
        tiles.times.update += t0.elapsed();
        tiles.times.steps += 1;
        if gpu_core::profile::enabled() {
            let t = &tiles.times;
            eprintln!(
                "stage resident update: {:.0} ms total = grad read {:.0} + value encode {:.0} + value write {:.0} + master/state/arithmetic {:.0}",
                t.update.as_secs_f64() * 1e3,
                t.grad_read.as_secs_f64() * 1e3,
                t.value_encode.as_secs_f64() * 1e3,
                t.value_write.as_secs_f64() * 1e3,
                (t.update.saturating_sub(t.grad_read + t.value_encode + t.value_write)).as_secs_f64() * 1e3,
            );
        }
        if gpu_core::profile::enabled() {
            eprintln!("stage resident update phases: {:?}", self.state.take_phase_times());
        }
        self.times.add(&tiles.times);
        self.zero_grads(ops);
        Ok(StepReport { step, grad_multiplier })
    }

    // ---- layer streaming -------------------------------------------------------------------------------------

    /// The tensors of `layer`, in specification order.
    pub fn layer_tensors(&self, layer: usize) -> &[usize] {
        self.window.as_ref().and_then(|w| w.by_layer.get(&(layer as u32))).map_or(&[], Vec::as_slice)
    }

    /// Copy `layer`'s stored values into the device slots its tensors use (a no-op where a slot already holds the
    /// current value, and for a build with every layer resident). Call before the forward or the backward reaches the
    /// layer.
    pub fn load_layer(&mut self, ops: &dyn DeviceIo, layer: usize) -> io::Result<()> {
        let Some(tensors) = self.window.as_ref().and_then(|w| w.by_layer.get(&(layer as u32)).cloned()) else { return Ok(()) };
        self.load_tensors(ops, &tensors)
    }

    /// Copy the stored values of `tensors` from the host into their device slots, where a slot does not already hold
    /// the current value.
    fn load_tensors(&mut self, ops: &dyn DeviceIo, tensors: &[usize]) -> io::Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(sh), Some(w)) = (&mut self.sharded, &mut self.window) {
            return sh.load(ops, tensors, &mut w.slot_holds, &w.slot_of, &w.versions, &w.by_layer);
        }
        let Some(w) = &mut self.window else { return Ok(()) };
        let mut waited = false;
        let mut buf = TileBuf::default();
        for &ti in tensors {
            let slot = w.slot_of[ti];
            if w.slot_holds[slot] == Some((ti, w.versions[ti])) {
                continue;
            }
            if !waited {
                // Work queued by the layer that used the slot last still reads it.
                ops.gpu().poll_wait();
                waited = true;
            }
            let d = &self.descs[ti];
            let numel = d.numel() as usize;
            let t0 = std::time::Instant::now();
            match self.specs[ti].read {
                DeviceRead::Stored => {
                    for start in (0..numel).step_by(self.tile) {
                        let n = self.tile.min(numel - start);
                        w.host.read_encoded(ti, start, n, &mut buf)?;
                        let tile = Tile { elems: start as u64..(start + n) as u64, payload: &buf.payload, scales: buf.scales.iter().map(|s| s.as_slice()).collect() };
                        rewrite_tile(ops, &w.slot_weights[slot], d, &tile).map_err(invalid)?;
                    }
                }
                DeviceRead::F32 => {
                    let Weight::F32 { w: dst, .. } = &w.slot_weights[slot] else { unreachable!("a widened slot is f32 storage") };
                    let mut values = vec![0f32; self.tile.min(numel)];
                    for start in (0..numel).step_by(self.tile) {
                        let n = self.tile.min(numel - start);
                        w.host.read(ti, start, &mut values[..n])?;
                        ops.upload_gpu().write_f32_at(dst, start as u64, &values[..n]);
                    }
                }
            }
            self.times.value_write += t0.elapsed();
            w.slot_holds[slot] = Some((ti, w.versions[ti]));
        }
        Ok(())
    }

    /// [`Self::load_layer`] for the backward of `layer`, and prepare the gradient lanes its tensors accumulate into:
    /// cleared, or holding the gradient carried from the layer's earlier visits of this pass ([`Self::carry_layer`]),
    /// so the visit's kernels add into exactly the sum a build holding every layer would hold at that point.
    pub fn begin_layer_backward(&mut self, ops: &dyn DeviceIo, layer: usize) -> io::Result<()> {
        self.load_layer(ops, layer)?;
        if let Some(w) = &self.window {
            let tensors: Vec<usize> = w.by_layer.get(&(layer as u32)).cloned().unwrap_or_default();
            let lanes: Vec<&DeviceBuffer> = tensors.iter().filter(|&&ti| self.carry[ti].is_none()).map(|&ti| &self.grads[ti]).collect();
            ops.gpu().submit(&lanes, &[]);
            for &ti in &tensors {
                if let Some(carried) = &self.carry[ti] {
                    ops.gpu().write_f32(&self.grads[ti], carried);
                }
            }
            ops.gpu().flush();
        }
        Ok(())
    }

    /// Open a backward pass over the layers (see [`StreamPass`]). An updating pass opens the next optimizer step.
    pub fn begin_pass(&mut self, pass: StreamPass) {
        let n = self.specs.len();
        let updating = !matches!(pass, StreamPass::Measure);
        #[cfg(not(target_arch = "wasm32"))]
        let step = match &mut self.sharded {
            Some(sh) => sh.begin_pass(updating),
            None if updating => self.state.begin_step(),
            None => 0,
        };
        #[cfg(target_arch = "wasm32")]
        let step = if updating { self.state.begin_step() } else { 0 };
        if let Some(w) = &mut self.window {
            w.pass = Some(PassState { pass, tensor_sum: vec![None; n], updated: vec![false; n], running: 0.0, min_multiplier: f32::INFINITY, step, reduced: None });
        }
        self.carry.iter_mut().for_each(|c| *c = None);
    }

    /// One visit of `layer`'s backward is complete but the pass visits the layer again (a recurrent-depth model runs
    /// one layer in every step of its recurrence): take the lane, which holds the gradient of every visit so far (the
    /// next visit starts from it, [`Self::begin_layer_backward`]), into the layer's host carry, so other layers can
    /// reuse the lane meanwhile. The layer is finished by [`Self::finish_carried`] once the backward is complete.
    /// Carried gradients are f32.
    pub fn carry_layer(&mut self, ops: &dyn DeviceIo, layer: usize) -> io::Result<()> {
        if self.parameter_sharded() {
            return Err(invalid("carry_layer: a parameter-sharded build reduces each layer once; a backward that visits a layer more than once is not sharded".into()));
        }
        if self.cfg.grad != GradDtype::F32 {
            return Err(invalid(format!("carry_layer: a layer visited more than once carries f32 gradients, not {:?}", self.cfg.grad)));
        }
        let w = self.window.as_ref().ok_or_else(|| invalid("carry_layer: this build keeps every layer resident".into()))?;
        let tensors = w.by_layer.get(&(layer as u32)).cloned().unwrap_or_default();
        for ti in tensors {
            let numel = self.specs[ti].numel();
            match &mut self.carry[ti] {
                Some(c) => ops.read_range_into(&self.grads[ti], 0, c),
                slot @ None => *slot = Some(ops.read_range(&self.grads[ti], 0, numel)),
            }
        }
        Ok(())
    }

    /// The backward of a pass that visits layers more than once is complete: finish every layer with carried
    /// gradients, the last first, as [`Self::finish_layer`] would have once its gradient was complete. Each layer's
    /// carry goes back into its lane, so the norm and the update are the ones a single-visit pass computes.
    pub fn finish_carried(&mut self, ops: &dyn DeviceIo) -> io::Result<()> {
        let w = self.window.as_mut().ok_or_else(|| invalid("finish_carried: this build keeps every layer resident".into()))?;
        let mut pass = w.pass.take().ok_or_else(|| invalid("finish_carried: no pass is open (call begin_pass)".into()))?;
        let layers: Vec<(u32, Vec<usize>)> = w.by_layer.iter().rev().map(|(l, t)| (*l, t.clone())).collect();
        let mut result = Ok(());
        for (_, tensors) in layers {
            if !tensors.iter().any(|&ti| self.carry[ti].is_some()) {
                continue;
            }
            for &ti in &tensors {
                let numel = self.specs[ti].numel();
                let carried = self.carry[ti].take().unwrap_or_else(|| vec![0.0; numel]);
                ops.gpu().write_f32(&self.grads[ti], &carried);
            }
            result = self.finish_layer_in(ops, &mut pass, &tensors);
            if result.is_err() {
                break;
            }
        }
        if let Some(w) = &mut self.window {
            w.pass = Some(pass);
        }
        result
    }

    /// Add `sum_sq`, the squared norm of gradients this state does not hold that are already complete (a trainer's
    /// head), to the running norm of the open pass; layers finished after this clip by a norm that includes it.
    pub fn add_external_sum_sq(&mut self, sum_sq: f64) {
        if let Some(pass) = self.window.as_mut().and_then(|w| w.pass.as_mut()) {
            pass.running += sum_sq;
        }
    }

    /// How a layer-streamed step clips by the global norm.
    pub fn clip_pass(&self) -> ClipPass {
        self.cfg.clip_pass
    }

    /// The device gradient-norm reduction of this build, for a trainer measuring gradients it holds itself.
    pub fn device_norm(&self) -> &DeviceGradNorm {
        &self.norm
    }

    /// `layer`'s gradients are complete (its backward has been submitted): measure them on the device, and in an
    /// updating pass apply the update right away. The layer's new stored values are visible to the next load of it;
    /// no later layer of this pass reads them. With `defer_publication` the layer's new values wait in a
    /// [`DeferredPublish`] store and reach the host copy together, so a layer is never half updated. A
    /// parameter-sharded build only issues the layer's reduction here and measures and updates the layer at the next
    /// layer's finish or [`Self::finish_reductions`] (the end of the pass), so the reduction overlaps that backward.
    pub fn finish_layer(&mut self, ops: &dyn DeviceIo, layer: usize) -> io::Result<()> {
        let w = self.window.as_mut().ok_or_else(|| invalid("finish_layer: this build keeps every layer resident".into()))?;
        let mut pass = w.pass.take().ok_or_else(|| invalid("finish_layer: no pass is open (call begin_pass)".into()))?;
        let tensors = w.by_layer.get(&(layer as u32)).cloned().unwrap_or_default();
        let result = self.finish_layer_in(ops, &mut pass, &tensors);
        if let Some(w) = &mut self.window {
            w.pass = Some(pass);
        }
        result
    }

    fn finish_layer_in(&mut self, ops: &dyn DeviceIo, pass: &mut PassState, tensors: &[usize]) -> io::Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(sh), Some(w)) = (&mut self.sharded, &mut self.window) {
            // The previous layer's reduction ran under this layer's backward: read it now, before this layer's
            // reduction joins the queue its scalar all-reduce would otherwise wait behind.
            complete_sharded(sh, &mut w.versions, pass, self.cfg.rule)?;
            sh.reduce_layer(ops, tensors)?;
            pass.reduced = Some(tensors.to_vec());
            return Ok(());
        }
        let items: Vec<NormItem<'_>> = tensors.iter().map(|&ti| NormItem { buf: &self.grads[ti], numel: self.specs[ti].grad_numel(), dtype: self.cfg.grad }).collect();
        let t0 = std::time::Instant::now();
        let sums = self.norm.sum_sq_each(ops.gpu(), &items);
        self.times.grad_read += t0.elapsed();
        for (&ti, &sum) in tensors.iter().zip(&sums) {
            pass.tensor_sum[ti] = Some(sum);
            pass.running += sum;
        }
        let (lr, multiplier) = match pass.pass {
            StreamPass::Measure => return Ok(()),
            StreamPass::Update { lr, grad_multiplier } => (lr, grad_multiplier),
            StreamPass::Running { lr, clip, extra_scale, .. } => (lr, optim::grad_multiplier(pass.running, clip, extra_scale)),
        };
        pass.min_multiplier = pass.min_multiplier.min(multiplier);
        let t0 = std::time::Instant::now();
        let mut tiles = tiles!(self, ops);
        if self.cfg.defer_publication {
            let numels: Vec<usize> = (0..self.specs.len()).map(|ti| if tensors.contains(&ti) { self.specs[ti].numel() } else { 0 }).collect();
            let layout = tensor_layout(&numels, StateFormat::F32);
            let pending = BlockStateStorage::new(layout.clone(), MemBacking::zeroed(layout.total_bytes()), self.tile).map_err(|e| invalid(e.to_string()))?;
            let mut params = DeferredPublish::new(&mut tiles, pending, numels, self.tile);
            for &ti in tensors {
                self.state.update_tensor(&mut params, ti, lr, multiplier)?;
            }
            params.publish()?;
        } else {
            for &ti in tensors {
                self.state.update_tensor(&mut tiles, ti, lr, multiplier)?;
            }
        }
        tiles.times.update += t0.elapsed();
        self.times.add(&tiles.times);
        for &ti in tensors {
            pass.updated[ti] = true;
        }
        Ok(())
    }

    /// Read the reduction of the last finished layer of a parameter-sharded pass and apply what it decides (its norm,
    /// and in an updating pass its update), which [`Self::finish_layer`] leaves for the next layer's finish. The end of
    /// the pass does it; a trainer that issues other collectives after the backward calls it first, so every rank's
    /// operations keep the layers' order. A no-op otherwise.
    pub fn finish_reductions(&mut self) -> io::Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(sh), Some(w)) = (&mut self.sharded, &mut self.window) {
            if let Some(pass) = w.pass.as_mut() {
                return complete_sharded(sh, &mut w.versions, pass, self.cfg.rule);
            }
        }
        Ok(())
    }

    /// Close the pass opened by [`Self::begin_pass`]: every tensor of the model must have been finished.
    pub fn end_pass(&mut self) -> io::Result<PassReport> {
        self.finish_reductions()?;
        let w = self.window.as_mut().ok_or_else(|| invalid("end_pass: this build keeps every layer resident".into()))?;
        let pass = w.pass.take().ok_or_else(|| invalid("end_pass: no pass is open".into()))?;
        let updating = !matches!(pass.pass, StreamPass::Measure);
        let missing = |i: usize| invalid(format!("end_pass: tensor '{}' (layer {:?}) was not finished before the pass ended", self.specs[i].name, self.specs[i].layer()));
        let linear = |i: &usize| !self.specs[*i].is_table();
        if let Some(i) = (0..self.specs.len()).filter(linear).find(|&i| pass.tensor_sum[i].is_none()) {
            return Err(missing(i));
        }
        if let Some(i) = (0..self.specs.len()).filter(linear).find(|&i| updating && !pass.updated[i]) {
            return Err(missing(i));
        }
        if updating {
            self.times.steps += 1;
        }
        let sum_sq = match pass.pass {
            StreamPass::Running { .. } => pass.running,
            _ => pass.tensor_sum.iter().flatten().sum(),
        };
        // A parameter-sharded rank measured its slices: the pass's norm is the group's.
        #[cfg(not(target_arch = "wasm32"))]
        let sum_sq = match (&self.sharded, pass.pass) {
            // A running pass summed the group's norm layer by layer already.
            (Some(sh), StreamPass::Measure | StreamPass::Update { .. }) => sh.global_sum(sum_sq)?,
            _ => sum_sq,
        };
        Ok(PassReport { step: pass.step, sum_sq, min_multiplier: if updating { pass.min_multiplier } else { 1.0 } })
    }

    /// The tensors of this build that are tables ([`ResidentRole::Table`]).
    pub fn tables(&self) -> Vec<usize> {
        (0..self.specs.len()).filter(|&i| self.specs[i].is_table()).collect()
    }

    /// Sum of squares of the tables' gradients, reduced on the device. A layer-streamed pass covers only the layers:
    /// its trainer counts the tables with the parameters it holds itself.
    pub fn table_grad_sum_sq(&mut self, ops: &dyn DeviceIo) -> io::Result<f64> {
        let tables = self.tables();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sh) = &mut self.sharded {
            return sh.tables_sum_sq(ops, &tables);
        }
        let items: Vec<NormItem<'_>> = tables.iter().map(|&ti| NormItem { buf: &self.grads[ti], numel: self.specs[ti].numel(), dtype: self.cfg.grad }).collect();
        let t0 = std::time::Instant::now();
        let sum = self.norm.sum_sq_each(ops.gpu(), &items).iter().sum();
        self.times.grad_read += t0.elapsed();
        Ok(sum)
    }

    /// Update every table of a layer-streamed build from its complete gradient, multiplied by `grad_multiplier` (the
    /// clip and the accumulation scale, decided once the backward is done), in the step the latest pass opened, and
    /// put the new values on the device. A resident build updates its tables with every other tensor in
    /// [`Self::step_scaled`].
    pub fn update_tables(&mut self, ops: &dyn DeviceIo, lr: f32, grad_multiplier: f32) -> io::Result<()> {
        if self.window.is_none() {
            return Err(invalid("update_tables: a resident build updates its tables in step_scaled".into()));
        }
        let tables = self.tables();
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(sh), Some(w)) = (&mut self.sharded, &mut self.window) {
            sh.update_tables(ops, &tables, lr, grad_multiplier, self.cfg.rule)?;
            for &ti in &tables {
                w.versions[ti] += 1;
            }
            return self.load_tensors(ops, &tables);
        }
        let t0 = std::time::Instant::now();
        let mut tiles = tiles!(self, ops);
        for &ti in &tables {
            self.state.update_tensor(&mut tiles, ti, lr, grad_multiplier)?;
        }
        tiles.times.update += t0.elapsed();
        self.times.add(&tiles.times);
        self.load_tensors(ops, &tables)
    }

    /// The update rule in force.
    pub fn rule(&self) -> Rule {
        self.cfg.rule
    }

    /// Use `rule` from the next step on (same state slots as the configured rule).
    pub fn set_rule(&mut self, rule: Rule) {
        self.cfg.rule = rule;
        self.state.set_rule(rule);
    }

    /// The master copy of tensor `i` (the stored value, decoded, when it has none).
    pub fn read_master(&mut self, ops: &dyn DeviceIo, i: usize) -> io::Result<Vec<f32>> {
        self.require_whole_state("read_master")?;
        let numel = self.descs[i].numel() as usize;
        let mut out = vec![0f32; numel];
        let mut tiles = tiles!(self, ops);
        for start in (0..numel).step_by(self.tile) {
            let n = self.tile.min(numel - start);
            self.state.read_master(&mut tiles, i, start, &mut out[start..start + n])?;
        }
        Ok(out)
    }

    /// Replace tensor `i`'s master copy with `data` and re-encode the stored weight from it.
    pub fn write_master(&mut self, ops: &dyn DeviceIo, i: usize, data: &[f32]) -> io::Result<()> {
        self.require_whole_state("write_master")?;
        let numel = self.descs[i].numel() as usize;
        if data.len() != numel {
            return Err(invalid(format!("{}: {} values for {numel} elements", self.specs[i].name, data.len())));
        }
        let mut tiles = tiles!(self, ops);
        for start in (0..numel).step_by(self.tile) {
            let n = self.tile.min(numel - start);
            self.state.set_master(i, start, &data[start..start + n])?;
            tiles.write_value(i, start, &data[start..start + n], Rounding::NEAREST)?;
        }
        self.refresh_tables(ops)
    }

    /// Put the host copy of every table on the device again after it changed outside an update (a restore, a written
    /// master): a layer reloads when the backward or forward next reaches it, a table holds its slot for the whole run.
    /// A no-op for a build whose weights are all resident (it writes the device weights directly).
    fn refresh_tables(&mut self, ops: &dyn DeviceIo) -> io::Result<()> {
        let tables = self.tables();
        self.load_tensors(ops, &tables)
    }

    /// The layer-at-a-time step: `body` updates tensors with [`LayeredStep::update`] as their gradients
    /// complete; the new values are published to the device together after `body` returns, so every gradient of
    /// the step was taken against one parameter version. `grad_multiplier` folds the clip and the accumulation
    /// scale (a trainer that cannot hold every gradient computes the norm as it goes). Gradients are zeroed
    /// after the publication.
    pub fn layered_step<R>(&mut self, ops: &dyn DeviceIo, lr: f32, grad_multiplier: f32, body: impl FnOnce(&mut LayeredStep<'_, '_>) -> io::Result<R>) -> io::Result<R> {
        self.require_resident("layered_step")?;
        self.require_dense_gradients("layered_step")?;
        let numels: Vec<usize> = self.specs.iter().map(ResidentSpec::numel).collect();
        let layout = tensor_layout(&numels, StateFormat::F32);
        let mut live = tiles!(self, ops);
        let pending = BlockStateStorage::new(layout.clone(), MemBacking::zeroed(layout.total_bytes()), self.tile).map_err(|e| invalid(e.to_string()))?;
        let mut params = DeferredPublish::new(&mut live, pending, numels, self.tile);
        self.state.begin_step();
        let out = {
            let mut step = LayeredStep { state: &mut self.state, params: &mut params, lr, grad_multiplier };
            body(&mut step)?
        };
        params.publish()?;
        self.zero_grads(ops);
        Ok(out)
    }

    /// Stream the master weights (the stored value where a tensor has none) into `sink` encoded as `dst[i]` for
    /// tensor `i`, one tile at a time: the export is a re-encoding of the highest-precision copy, not of the
    /// already-quantized resident weights.
    pub fn export(&mut self, ops: &dyn DeviceIo, dst: &[QuantEncoding], sink: &mut dyn TensorSink) -> io::Result<ExportReport> {
        self.require_whole_state("export")?;
        let descs = self.export_descriptors(dst)?;
        let mut tiles = tiles!(self, ops);
        self.state.export_masters(&mut tiles, &descs, &self.registry, sink, self.tile)
    }

    /// [`Self::export`] of a parameter-sharded build: every rank calls it in step (each unit is gathered over the
    /// group), only the rank holding `sink` writes. The masters are encoded as `dst[i]` for tensor `i`, one tile at a
    /// time; no rank holds more than one unit. For a build that is not sharded, `sink` is required and this is
    /// [`Self::export`].
    pub fn export_collective(&mut self, ops: &dyn DeviceIo, dst: &[QuantEncoding], sink: Option<&mut dyn TensorSink>) -> io::Result<()> {
        let descs = self.export_descriptors(dst)?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sh) = &self.sharded {
            ops.gpu().flush();
            let tile = lcm(aligned_tile(&descs, self.tile) as u64, 4) as usize;
            return sh.export(&descs, &self.registry, tile, sink);
        }
        let sink = sink.ok_or_else(|| invalid("export_collective: a build that is not sharded exports on the rank that writes".into()))?;
        self.export(ops, dst, sink).map(drop)
    }

    /// The descriptors an export to `dst` writes, one per tensor.
    pub fn export_descriptors(&self, dst: &[QuantEncoding]) -> io::Result<Vec<TensorDescriptor>> {
        if dst.len() != self.specs.len() {
            return Err(invalid(format!("{} destination encodings for {} tensors", dst.len(), self.specs.len())));
        }
        Ok(self.specs.iter().zip(dst).map(|(s, e)| TensorDescriptor::new(s.name.clone(), vec![s.n as u64, s.k as u64], e.clone())).collect())
    }

    /// Write the trained model of a resident build as a model's brain checkpoint, whether its parameters are sharded or
    /// not (what [`crate::Model::save_sharded`] and a family's save of a resident build ask): every rank of a
    /// parameter-sharded group calls it and the rank given `path` writes; a build that is not sharded writes on the one
    /// rank, so `path` is required. The resident linears and tables are written streamed from their masters one unit
    /// at a time ([`Self::export_collective`]) at the tier they train in: f32 for an f32 build, bf16 for every
    /// narrower one (the bf16 a sharded build runs, and for an fp8, int8 or nf4 build the master's bf16 rather than a
    /// lossy re-encoding), so the checkpoint and its export keep that tier instead of widening it to f32. The model's
    /// other parameters (`rest`, held whole: the norms) are f32 from `read_rest`. The file carries `config` and `card`.
    pub fn save_checkpoint(&mut self, ops: &dyn DeviceIo, path: Option<&std::path::Path>, rest: &[(String, usize)], read_rest: &dyn Fn(&str) -> Vec<f32>, config: &serde_json::Value, card: Option<&checkpoint::st::ModelCard>) -> Result<(), String> {
        ops.gpu().flush();
        let encodings = vec![self.saved_tier().encoding(); self.specs.len()];
        let Some(path) = path else {
            return self.export_collective(ops, &encodings, None).map_err(|e| e.to_string());
        };
        let rest: Vec<(String, Vec<u64>)> = rest.iter().map(|(n, numel)| (n.clone(), vec![*numel as u64])).collect();
        self.save_file(ops, path, &encodings, &|_| None, &rest, read_rest, config, card)
    }

    /// [`Self::save_checkpoint`] on the rank that writes, with this state's tensors shaped as `shape_of` names them
    /// (`None`: the state's `[n, k]`; a model that streams whole stacked tensors as `[1, numel]` rows gives their
    /// published shapes back) and the other tensors `rest` as `(name, shape)`.
    #[allow(clippy::too_many_arguments)] // the file's two parts, their shapes and its header
    pub fn save_checkpoint_shaped(&mut self, ops: &dyn DeviceIo, path: &std::path::Path, shape_of: &dyn Fn(&str) -> Option<Vec<u64>>, rest: &[(String, Vec<u64>)], read_rest: &dyn Fn(&str) -> Vec<f32>, config: &serde_json::Value, card: Option<&checkpoint::st::ModelCard>) -> Result<(), String> {
        ops.gpu().flush();
        let encodings = vec![self.saved_tier().encoding(); self.specs.len()];
        self.save_file(ops, path, &encodings, shape_of, rest, read_rest, config, card)
    }

    /// The tier a save writes this state's tensors at: f32 for an f32 build, bf16 for every narrower one.
    fn saved_tier(&self) -> ResidentValue {
        if self.cfg.value == ResidentValue::F32 {
            ResidentValue::F32
        } else {
            ResidentValue::Bf16
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn save_file(&mut self, ops: &dyn DeviceIo, path: &std::path::Path, encodings: &[QuantEncoding], shape_of: &dyn Fn(&str) -> Option<Vec<u64>>, rest: &[(String, Vec<u64>)], read_rest: &dyn Fn(&str) -> Vec<f32>, config: &serde_json::Value, card: Option<&checkpoint::st::ModelCard>) -> Result<(), String> {
        let mut linear = self.export_descriptors(encodings).map_err(|e| e.to_string())?;
        for d in &mut linear {
            if let Some(shape) = shape_of(&d.name) {
                if shape.iter().product::<u64>() != d.numel() {
                    return Err(format!("{}: shape {shape:?} holds {} elements, the state {}", d.name, shape.iter().product::<u64>(), d.numel()));
                }
                d.shape = shape;
            }
        }
        let rest: Vec<TensorDescriptor> = rest.iter().map(|(n, shape)| TensorDescriptor::new(n.clone(), shape.clone(), QuantEncoding::f32())).collect();
        let all: Vec<TensorDescriptor> = linear.iter().chain(&rest).cloned().collect();
        let shown = path.display();
        let mut sink = checkpoint::packed::SafetensorsSink::create_carded(path, &all, config, card).map_err(|e| format!("{shown}: {e}"))?;
        if self.parameter_sharded() {
            self.export_collective(ops, encodings, Some(&mut sink)).map_err(|e| e.to_string())?;
        } else {
            self.export(ops, encodings, &mut sink).map_err(|e| e.to_string())?;
        }
        for d in &rest {
            let bytes: Vec<u8> = read_rest(&d.name).iter().flat_map(|v| v.to_le_bytes()).collect();
            if bytes.len() as u64 != 4 * d.numel() {
                return Err(format!("{}: {} values read, its shape holds {}", d.name, bytes.len() / 4, d.numel()));
            }
            let elems = 0..bytes.len() as u64 / 4;
            sink.begin(d)?;
            sink.write_tile(d, &Tile { elems, payload: &bytes, scales: Vec::new() })?;
            sink.finish(d)?;
        }
        sink.commit().map_err(|e| format!("{shown}: {e}"))
    }

    /// Atomically commit values, master, moments, step, seed and the trainer's schedule.
    pub fn commit(&mut self, ops: &dyn DeviceIo, dir: &CheckpointDir, run: &RunState) -> io::Result<PathBuf> {
        // A parameter-sharded rank commits its slices (and the group's layout), one file of its own.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sh) = &self.sharded {
            ops.gpu().flush();
            return sh.save(dir.root(), run.step);
        }
        let mut tiles = tiles!(self, ops);
        self.state.commit(dir, &mut tiles, run)
    }

    /// The run state to commit now, given the trainer's schedule scalars and RNG counter.
    pub fn run_state(&self, rng_counter: u64, schedule: Vec<(String, f64)>) -> RunState {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sh) = &self.sharded {
            return RunState { step: sh.step, seed: self.state.seed(), rng_counter, schedule };
        }
        self.state.run_state(rng_counter, schedule)
    }

    /// Restore the newest valid checkpoint into the master, the state and the device weights.
    pub fn restore(&mut self, ops: &dyn DeviceIo, dir: &CheckpointDir) -> io::Result<Option<RunState>> {
        self.require_whole_state("restore")?;
        let mut tiles = tiles!(self, ops);
        let run = self.state.restore(dir, &mut tiles)?;
        self.refresh_tables(ops)?;
        Ok(run)
    }

    /// [`Self::restore`] of exactly the checkpoint committed at optimizer step `step`.
    pub fn restore_at(&mut self, ops: &dyn DeviceIo, dir: &CheckpointDir, step: u32) -> io::Result<Option<RunState>> {
        // A parameter-sharded rank restores its slices (from its own file, or resliced from every rank's when the
        // layout changed); every slot is then stale and the tables are gathered again. A collective: every rank calls.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sh) = &mut self.sharded {
            ops.gpu().flush();
            sh.restore(dir.root(), step)?;
            if let Some(w) = &mut self.window {
                w.slot_holds.iter_mut().for_each(|h| *h = None);
            }
            let tables = self.tables();
            self.load_tensors(ops, &tables)?;
            return Ok(Some(RunState { step, seed: self.state.seed(), rng_counter: 0, schedule: Vec::new() }));
        }
        self.require_whole_state("restore_at")?;
        let mut tiles = tiles!(self, ops);
        let run = self.state.restore_at(dir, &mut tiles, step)?;
        self.refresh_tables(ops)?;
        Ok(run)
    }
}

/// The updates of one layer-at-a-time step. See [`ResidentFullFt::layered_step`].
pub struct LayeredStep<'a, 'b> {
    state: &'a mut TrainState,
    params: &'a mut DeferredPublish<'b, MemBacking>,
    lr: f32,
    grad_multiplier: f32,
}

impl LayeredStep<'_, '_> {
    /// Update tensor `i` from its (complete) device gradient. The new value waits for the publication.
    pub fn update(&mut self, i: usize) -> io::Result<()> {
        self.state.update_tensor(self.params, i, self.lr, self.grad_multiplier)
    }
}

/// A resident low-precision full fine-tune a model is built for: how the linears are held and updated
/// (`cfg`), what the machine offers (`capacity`) and what else the run needs (`others`: the activations and the
/// parameters outside the resident state). Shared by every model that builds on [`ResidentFullFt`].
#[derive(Clone, Debug)]
pub struct ResidentPlan {
    pub cfg: ResidentFtConfig,
    pub capacity: Capacity,
    pub others: Vec<Demand>,
}

impl ResidentPlan {
    pub fn budget(&self) -> ResidentBudget<'_> {
        ResidentBudget { capacity: self.capacity, others: &self.others, authorized: Authorized::none() }
    }
}

/// What happens inside a backward pass over the layers of a layer-streamed build (see [`ResidentBackward`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerEvent {
    /// The head and final norm gradients are complete; layers follow, the last first.
    AfterHead,
    /// The backward of `layer` is about to be submitted: load its weights and clear its gradients.
    BeforeBackward(usize),
    /// The backward of `layer` has been submitted: its gradients are complete.
    AfterBackward(usize),
    /// One visit of `layer`'s backward has been submitted and the pass visits it again: carry its gradients
    /// ([`ResidentFullFt::carry_layer`]).
    AfterVisit(usize),
    /// The backward of a pass that visits layers more than once is complete: finish them
    /// ([`ResidentFullFt::finish_carried`]).
    AfterVisits,
}

/// The part of a model the generic resident update drives: the parameters outside the resident state (the norms, and
/// whatever else the model keeps in its own store), trained by the model's own device optimizer, and the model's
/// backward.
pub trait ResidentBackward {
    /// Send the work the model has recorded on its own handle to the device (see [`ResidentFullFt`]'s ordering note).
    fn flush_backward(&self);
    /// Clear the gradients of the parameters outside the resident state.
    fn zero_remainder_grads(&self);
    /// Their sum of squares, reduced on the device with `norm`.
    fn remainder_grad_sum_sq(&self, norm: &DeviceGradNorm) -> f64;
    /// Run one backward over the layers of a layer-streamed build, reporting each [`LayerEvent`] in order; the first
    /// error stops the pass.
    fn backward_pass(&self, on: &mut dyn FnMut(LayerEvent) -> io::Result<()>) -> io::Result<()>;
    /// Update the remainder with the device optimizer for the step `args` describes, its gradients multiplied by
    /// `grad_multiplier` (the clip is already folded in: the optimizer must not clip again).
    fn update_remainder(&self, args: &StepArgs, grad_multiplier: f32);
    /// The remainder's gradients where they live on the device: what a parameter-sharded build sums over its group
    /// before measuring and updating the remainder, which every rank holds whole. The default names none, and a
    /// parameter-sharded step of such a model is refused by that reason.
    fn remainder_grads(&self) -> Result<crate::DeviceGrads, String> {
        Err("this model does not name the gradients of its parameters outside the resident state".into())
    }
}

/// The value of `result`, work of the resident build `ft` that a model's infallible entry point drives (a layer load
/// inside its forward, its optimizer step), or `None` when the build's group collective failed: the step is void and
/// the trainer ends the run on [`ResidentFullFt::collective_failure`] as the job's failure. Any other error is a defect
/// of the build and panics with what `what` names.
pub fn unless_group_failed<T>(ft: &RefCell<ResidentFullFt>, what: impl FnOnce() -> String, result: io::Result<T>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(_) if ft.borrow().collective_failure().is_some() => None,
        Err(e) => panic!("{}: {e}", what()),
    }
}

/// The run's per-step values of [`adamw_step`].
#[derive(Clone, Copy, Debug)]
pub struct StepArgs {
    pub step: u32,
    pub lr: f32,
    pub wd: f32,
    pub adam: Adam,
    /// The global gradient-norm bound over the resident linears AND the remainder.
    pub clip: Option<f32>,
    /// The accumulation scale folded into every gradient.
    pub extra_scale: f32,
}

/// One optimizer step of a resident build, whether its layers are all resident or streamed through a window: the
/// global gradient norm spans the resident linears and the model's remainder, and one multiplier (the accumulation
/// scale and the clip) reaches both. Returns the global norm the clip measured, `None` without a clip.
///
/// A resident build updates from the gradients the model's backward already left. A layer-streamed build runs the
/// backward here, because its layers are loaded and updated as it goes: once without a clip, twice with the exact
/// clip ([`ClipPass::TwoPass`]: the first pass measures the norm, the second updates), or once with the running clip.
pub fn adamw_step(host: &dyn ResidentBackward, ft: &RefCell<ResidentFullFt>, ops: &dyn DeviceIo, args: &StepArgs) -> io::Result<Option<f32>> {
    let StepArgs { step, lr, wd, adam, clip, extra_scale } = *args;
    {
        // The run's AdamW hyper-parameters reach an AdamW state; an Adafactor state keeps its own.
        let mut ft = ft.borrow_mut();
        if matches!(ft.rule(), Rule::AdamW { .. }) {
            ft.set_rule(Rule::AdamW { adam, wd });
        }

        debug_assert_eq!(ft.step_count() + 1, step, "the resident state and the run agree on the step index");
    }
    let norm = |sum_sq: f64| clip.map(|_| (sum_sq.sqrt() * f64::from(extra_scale)) as f32);
    host.flush_backward();
    if !ft.borrow().is_layer_streamed() {
        let remainder = || host.remainder_grad_sum_sq(ft.borrow().device_norm());
        let sum_sq = if clip.is_some() {
            let resident = ft.borrow_mut().grad_sum_sq(ops)?;
            resident + remainder()
        } else {
            0.0
        };
        let multiplier = optim::grad_multiplier(sum_sq, clip, extra_scale);
        ft.borrow_mut().step_scaled(ops, lr, multiplier)?;
        host.update_remainder(args, multiplier);
        return Ok(norm(sum_sq));
    }
    // Everything a layer pass does not cover: the model's own parameters and the tables. Both are updated once the
    // backward is complete, by the step's final multiplier.
    let remainder = || {
        host.flush_backward();
        let mut ft = ft.borrow_mut();
        io::Result::Ok(host.remainder_grad_sum_sq(ft.device_norm()) + ft.table_grad_sum_sq(ops)?)
    };
    // One backward over the layers under `pass`: layers are loaded as the backward reaches them, measured or updated
    // as their gradients complete.
    let run = |pass: StreamPass, after_head: &dyn Fn() -> io::Result<()>| -> io::Result<PassReport> {
        host.zero_remainder_grads();
        host.flush_backward();
        ft.borrow().zero_grads(ops);
        ft.borrow_mut().begin_pass(pass);
        host.backward_pass(&mut |event| {
            host.flush_backward();
            match event {
                LayerEvent::AfterHead => after_head(),
                LayerEvent::BeforeBackward(layer) => ft.borrow_mut().begin_layer_backward(ops, layer),
                LayerEvent::AfterBackward(layer) => ft.borrow_mut().finish_layer(ops, layer),
                LayerEvent::AfterVisit(layer) => ft.borrow_mut().carry_layer(ops, layer),
                LayerEvent::AfterVisits => ft.borrow_mut().finish_carried(ops),
            }
        })?;
        // A parameter-sharded rank holds the remainder whole: its gradient is the group's, summed now.
        #[cfg(not(target_arch = "wasm32"))]
        if ft.borrow().parameter_sharded() {
            ft.borrow_mut().finish_reductions()?;
            host.flush_backward();
            let grads = host.remainder_grads().map_err(|why| invalid(format!("parameter sharding: {why}")))?;
            ft.borrow().reduce_remainder(&grads)?;
        }
        ft.borrow_mut().end_pass()
    };
    let clip_pass = ft.borrow().clip_pass();
    let (multiplier, sum_sq) = match (clip, clip_pass) {
        (None, _) => {
            run(StreamPass::Update { lr, grad_multiplier: extra_scale }, &|| Ok(()))?;
            (extra_scale, 0.0)
        }
        (Some(_), ClipPass::TwoPass) => {
            let measured = run(StreamPass::Measure, &|| Ok(()))?;
            let sum_sq = measured.sum_sq + remainder()?;
            let multiplier = optim::grad_multiplier(sum_sq, clip, extra_scale);
            run(StreamPass::Update { lr, grad_multiplier: multiplier }, &|| Ok(()))?;
            (multiplier, sum_sq)
        }
        (Some(_), ClipPass::Running) => {
            // The head and final norm are complete after the first segment: they open the running norm. The rest of
            // the remainder (the embedding gradient completes last) is clipped by the full norm.
            let head = Cell::new(0.0);
            // A parameter-sharded rank holds no reduced head gradient yet (the remainder and the tables are summed over
            // the group once the backward is complete): its layers clip by the layers' running norm alone, softer than
            // with the head counted and never harder than the global clip.
            let sharded = ft.borrow().parameter_sharded();
            let report = run(StreamPass::Running { lr, clip, extra_scale }, &|| {
                if !sharded {
                    head.set(remainder()?);
                    ft.borrow_mut().add_external_sum_sq(head.get());
                }
                Ok(())
            })?;
            let sum_sq = report.sum_sq - head.get() + remainder()?;
            (optim::grad_multiplier(sum_sq, clip, extra_scale), sum_sq)
        }
    };
    host.flush_backward();
    ft.borrow_mut().update_tables(ops, lr, multiplier)?;
    host.update_remainder(args, multiplier);
    Ok(norm(sum_sq))
}

/// Read the reduction `pass` left pending on `sh` (see [`PassState::reduced`]): add the layer's norm to the pass and,
/// in an updating pass, update its slices by the multiplier the norm so far decides and mark its stored values stale.
#[cfg(not(target_arch = "wasm32"))]
fn complete_sharded(sh: &mut crate::resident_shard::ShardedLayers, versions: &mut [u64], pass: &mut PassState, rule: Rule) -> io::Result<()> {
    let Some(tensors) = pass.reduced.take() else { return Ok(()) };
    let local = sh.layer_sum_sq(&tensors);
    // A running clip needs the group's norm of every layer as it finishes (one scalar all-reduce); the other passes
    // sum the ranks' shares once, at the end of the pass.
    let (sum, updating) = match pass.pass {
        StreamPass::Measure => (local, None),
        StreamPass::Update { lr, grad_multiplier } => (local, Some((lr, grad_multiplier))),
        StreamPass::Running { lr, clip, extra_scale } => {
            let global = sh.device_sum(local)?;
            (global, Some((lr, optim::grad_multiplier(pass.running + global, clip, extra_scale))))
        }
    };
    if let Some((lr, multiplier)) = updating {
        sh.update_layer(&tensors, lr, multiplier, rule)?;
        pass.min_multiplier = pass.min_multiplier.min(multiplier);
    }
    for (i, &ti) in tensors.iter().enumerate() {
        pass.tensor_sum[ti] = Some(if i == 0 { sum } else { 0.0 });
        if updating.is_some() {
            pass.updated[ti] = true;
            versions[ti] += 1;
        }
    }
    pass.running += sum;
    Ok(())
}

fn lcm(a: u64, b: u64) -> u64 {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }
    a / gcd(a, b) * b
}
