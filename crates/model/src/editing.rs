// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! What a model offers a direct weight edit ([`EditSeams`]): reading the
//! activations an edit is solved from, and overriding rows of the residual
//! stream to find the representation an edit should write.
//!
//! An edit of a linear `W` at one site needs, at chosen positions of chosen
//! sequences, the linear's **input** (the key the edit is keyed on) and the
//! **residual stream** at a layer boundary (what the network carries forward).
//! Finding the representation to write takes one more seam: the rows of the
//! residual stream at one boundary **replaced** by caller-supplied vectors in
//! the forward, and the loss gradient with respect to those vectors read back
//! after the backward. Rows at or before the replaced position do not depend
//! on it in a causal model, so replacing a row with `h + delta` is the same as
//! adding `delta`, and the gradient read back is the gradient of `delta`.
//!
//! Positions are `(sequence, position)` pairs in the batch the caller set
//! ([`crate::Model::set_batch`]); the model maps them to its own row layout
//! (a build that trims a batch computes fewer rows than it was sized for).
//! A model that offers none of this returns `None` from
//! [`crate::Model::edit_seams`], and an edit refuses it by name.

/// A place in the network an edit reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tap<'a> {
    /// The residual stream at a boundary: `0` is the embedding output, `l` the
    /// output of layer `l - 1`, the last boundary is the input of the final norm.
    Residual(usize),
    /// The input of the linear stored as this tensor (an adapter site's name,
    /// [`crate::adapter::LinearSite::name`]); for a linear whose output a per-row gate scales, the gate folded in:
    /// what multiplies the weight in the residual write.
    LinearInput(&'a str),
    /// For a residual stream of several copies (hyper-connections: [`EditSeams::residual_width`] is a multiple of the
    /// linear's output width): the gain with which each copy takes the output of the linear stored as this tensor at
    /// the boundary after its sublayer, `[positions, copies]` (copy `j` of a row is words `j * out .. (j + 1) * out`).
    /// A change `dy` of the linear's output moves copy `j` of the stream by `gain_j * dy`. A model whose stream is one
    /// copy refuses it.
    WriteGains(&'a str),
}

/// A `(sequence, position)` pair of the current batch.
pub type Position = (u32, u32);

/// The seams a direct weight edit is computed through. Every method refuses
/// with a reason a caller can show when the build cannot serve it (a
/// decode-only build, quantized boundary residuals, a pipeline stage).
pub trait EditSeams {
    /// The residual stream's width.
    fn residual_width(&self) -> usize;

    /// The residual boundaries: `layers + 1`.
    fn boundaries(&self) -> usize;

    /// The leaf (as [`crate::Model::adapter_sites`] names it) of each layer's
    /// MLP output projection: the linear an association edit writes into.
    fn mlp_output_leaf(&self) -> &'static str;

    /// Run the current batch forward and read every tap at `positions`: one
    /// `[positions.len(), width]` row-major block per tap, in the order asked.
    fn capture(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String>;

    /// Replace `rows` rows of the residual stream at `boundary` in every
    /// following forward ([`Self::write_override`] says which and with what),
    /// and keep their loss gradient from every following backward
    /// ([`Self::override_grad`]). `None` removes the override. While it is
    /// set the backward need not compute any weight gradient (only the rows'
    /// gradient is read), and no weight may be trained. Rebuilds the recorded
    /// passes; set it once, not per batch.
    fn set_residual_override(&mut self, at: Option<(usize, u32)>) -> Result<(), String>;

    /// The rows the override replaces and their new values (`[positions.len(),
    /// width]`): exactly the row count [`Self::set_residual_override`] named.
    fn write_override(&self, positions: &[Position], values: &[f32]) -> Result<(), String>;

    /// The loss gradient of the overriding rows from the latest backward,
    /// `[rows, width]` in the order [`Self::write_override`] named them.
    fn override_grad(&self) -> Result<Vec<f32>, String>;
}

/// What a direct edit reads and changes of a model: the part of [`crate::Model`] an edit runs on (batches, the
/// teacher-forced forward and its backward, per-token objectives, the edit seams, the linear sites and their weights).
/// Every [`crate::Model`] is one; a model too large to be built from an init map (a checkpoint driven by its own
/// streaming runtime) implements it directly.
pub trait Editable {
    fn set_batch(&self, batch: crate::Batch);
    /// The loss of the batch set.
    fn forward(&self) -> f32;
    /// The backward of the last forward (with a residual override set: the override rows' gradient).
    fn backward(&self);
    fn zero_grads(&self);
    fn token_objectives(&self) -> Option<&dyn crate::training::TokenObjectives>;
    fn token_objectives_mut(&mut self) -> Option<&mut dyn crate::training::TokenObjectives>;
    fn edit_seams(&self) -> Option<&dyn EditSeams>;
    fn edit_seams_mut(&mut self) -> Option<&mut dyn EditSeams>;
    /// Every linear the model stores, editable or not ([`crate::Model::linear_sites`]).
    fn linear_sites(&self) -> Vec<crate::adapter::LinearSite>;
    /// A linear's weight in f32, `[out, in]`, as the forward multiplies it (any edit written included).
    fn read_weight(&self, name: &str) -> Vec<f32>;
    /// Replace a linear's weight (`[out, in]`) in every following forward.
    fn write_weight(&self, name: &str, data: &[f32]);
}

impl<M: crate::Model> Editable for M {
    fn set_batch(&self, batch: crate::Batch) {
        crate::Model::set_batch(self, batch)
    }
    fn forward(&self) -> f32 {
        crate::Model::forward(self)
    }
    fn backward(&self) {
        crate::Model::backward(self)
    }
    fn zero_grads(&self) {
        crate::Model::zero_grads(self)
    }
    fn token_objectives(&self) -> Option<&dyn crate::training::TokenObjectives> {
        crate::Model::token_objectives(self)
    }
    fn token_objectives_mut(&mut self) -> Option<&mut dyn crate::training::TokenObjectives> {
        crate::Model::token_objectives_mut(self)
    }
    fn edit_seams(&self) -> Option<&dyn EditSeams> {
        crate::Model::edit_seams(self)
    }
    fn edit_seams_mut(&mut self) -> Option<&mut dyn EditSeams> {
        crate::Model::edit_seams_mut(self)
    }
    fn linear_sites(&self) -> Vec<crate::adapter::LinearSite> {
        crate::Model::linear_sites(self)
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        crate::Model::read_weight(self, name)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        crate::Model::write_weight(self, name, data)
    }
}

/// The device side of a residual override ([`EditSeams::set_residual_override`]) for a model that records its
/// passes: the replacement rows and the plans the `anchor_rows_copy` kernel (pairs of `(source row, destination
/// row)`) is driven by. The model adds [`Self::replace_step`] after the layer that writes `boundary` in its
/// forward, and [`Self::take_grad_steps`] on the boundary's residual gradient once it is complete in its backward.
/// The model's device must register `anchor_rows_copy`.
pub struct RowOverride {
    /// The residual boundary whose rows are replaced.
    pub boundary: usize,
    rows: u32,
    width: u32,
    kernel: usize,
    /// The replacement rows, and the `(row of src, row of the stream)` pairs placing them.
    src: gpu_core::DeviceBuffer,
    plan: gpu_core::DeviceBuffer,
    /// The rows' loss gradient, the `(row of the residual gradient, row of grad)` pairs reading it, a zero row and the
    /// `(0, row of the residual gradient)` pairs clearing the replaced rows.
    grad: gpu_core::DeviceBuffer,
    grad_plan: gpu_core::DeviceBuffer,
    zero: gpu_core::DeviceBuffer,
    clear_plan: gpu_core::DeviceBuffer,
}

impl RowOverride {
    /// An override of `rows` rows of `width` at `boundary`.
    pub fn new(gpu: &gpu_core::Gpu, boundary: usize, rows: u32, width: u32) -> Result<Self, String> {
        let kernel = gpu.kernel_index("anchor_rows_copy").ok_or("residual override: kernel 'anchor_rows_copy' is not registered")?;
        let (block, words) = (u64::from(rows) * u64::from(width), u64::from(rows) * 2);
        Ok(RowOverride {
            boundary,
            rows,
            width,
            kernel,
            src: gpu.storage(block),
            plan: gpu.storage(words),
            grad: gpu.storage(block),
            grad_plan: gpu.storage(words),
            zero: gpu.storage(u64::from(width)),
            clear_plan: gpu.storage(words),
        })
    }

    /// How many rows it replaces.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// The step copying the replacement rows over `stream`, the residual stream at the boundary.
    pub fn replace_step(&self, gpu: &gpu_core::Gpu, stream: &gpu_core::DeviceBuffer) -> gpu_core::Step {
        gpu.step(self.kernel, &[&self.plan, &self.src, stream], &[self.rows, self.width], self.rows * self.width)
    }

    /// The steps copying the rows' gradient out of `d_stream` (the boundary's complete residual gradient) and then
    /// zeroing them there: a replaced row does not depend on the layers below it.
    pub fn take_grad_steps(&self, gpu: &gpu_core::Gpu, d_stream: &gpu_core::DeviceBuffer) -> Vec<gpu_core::Step> {
        let count = self.rows * self.width;
        vec![
            gpu.step(self.kernel, &[&self.grad_plan, d_stream, &self.grad], &[self.rows, self.width], count),
            gpu.step(self.kernel, &[&self.clear_plan, &self.zero, d_stream], &[self.rows, self.width], count),
        ]
    }

    /// Name the physical rows (`rows`, one per replaced row, in the caller's order) the next forwards replace with
    /// `values` (`[rows, width]`).
    pub fn write(&self, gpu: &gpu_core::Gpu, rows: &[u32], values: &[f32]) -> Result<(), String> {
        if rows.len() != self.rows as usize || values.len() != rows.len() * self.width as usize {
            return Err(format!("the override replaces {} rows of {}; got {} positions and {} values", self.rows, self.width, rows.len(), values.len()));
        }
        let pairs = |f: &dyn Fn(u32, u32) -> [u32; 2]| -> Vec<u32> { rows.iter().enumerate().flat_map(|(i, &r)| f(i as u32, r)).collect() };
        gpu.write(&self.plan, &pairs(&|i, r| [i, r]));
        gpu.write_f32(&self.src, values);
        gpu.write(&self.grad_plan, &pairs(&|i, r| [r, i]));
        gpu.write(&self.clear_plan, &pairs(&|_, r| [0, r]));
        gpu.write_f32(&self.zero, &vec![0.0; self.width as usize]);
        Ok(())
    }

    /// The rows' loss gradient from the latest backward, `[rows, width]` in the order [`Self::write`] named them.
    pub fn read_grad(&self, gpu: &gpu_core::Gpu) -> Vec<f32> {
        gpu.read(&self.grad, self.rows as usize * self.width as usize)
    }
}
