// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reading text in images with
// small, fast, fully convolutional recognizers for its clients. If your team
// needs expertise in recognizer architectures for embedded and edge devices
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The three recognizer trunks as one sequential graph of the shared
//! [`vision`] blocks, ending in a 1x1 classifier whose `[N, K, 1, T]` output is
//! the CTC logits.
//!
//! Every stage either halves both axes (a stride-2 conv or a 2x2 max pool)
//! while the width is above `T`, or pools only the height (an adaptive average
//! pool to `(h/2, T)`), so the classifier sees exactly one column per frame.

use std::collections::HashMap;

use gpu_core::DeviceBuffer;
use model::saved::SavedPolicy;
use paramstore::ParamStore;
use vision::blocks::{Act, AvgPool, CXBlock, Conv, ConvSpec, CxSpec, MaxPool, Norm, PoolSpec};
use vision::{Ctx, Shape};

use crate::config::{Arch, TextRecConfig};

/// One stage of the graph.
enum Layer {
    Conv(Box<Conv>),
    Max(MaxPool),
    Avg(AvgPool),
    Cx(Box<CXBlock>),
}

impl Layer {
    fn out(&self) -> &DeviceBuffer {
        match self {
            Layer::Conv(c) => c.out(),
            Layer::Max(m) => m.out(),
            Layer::Avg(a) => a.out(),
            Layer::Cx(x) => x.out(),
        }
    }

    fn out_shape(&self) -> Shape {
        match self {
            Layer::Conv(c) => c.out_shape,
            Layer::Max(m) => m.out_shape,
            Layer::Avg(a) => a.out_shape,
            Layer::Cx(x) => x.shape,
        }
    }

    fn param_list(&self) -> Vec<(String, usize)> {
        match self {
            Layer::Conv(c) => c.param_list(),
            Layer::Cx(x) => x.param_list(),
            Layer::Max(_) | Layer::Avg(_) => Vec::new(),
        }
    }

    fn forward(&self, ctx: &Ctx, ps: &ParamStore, x: &DeviceBuffer) {
        match self {
            Layer::Conv(c) => c.forward(ctx, ps, x),
            Layer::Max(m) => m.forward(ctx, x),
            Layer::Avg(a) => a.forward(ctx, x),
            Layer::Cx(b) => b.forward(ctx, ps, x),
        }
    }

    fn set_eval(&self, eval: bool) {
        match self {
            Layer::Conv(c) => c.set_eval(eval),
            Layer::Cx(x) => x.set_eval(eval),
            Layer::Max(_) | Layer::Avg(_) => {}
        }
    }
}

/// The trunk and classifier, with the gradient buffers its backward writes.
pub struct Net {
    pub in_shape: Shape,
    layers: Vec<Layer>,
    /// `d_in[i]`: the gradient wrt layer `i`'s input, for layers that do not own
    /// one (convs and ConvNeXt blocks; pools keep their own). `None` for the
    /// first layer, whose input is the image.
    d_in: Vec<Option<DeviceBuffer>>,
}

struct Builder<'a, 'g> {
    ctx: &'a Ctx<'g>,
    train: bool,
    layers: Vec<Layer>,
    shape: Shape,
    frames: u32,
}

impl Builder<'_, '_> {
    fn name(&self) -> String {
        format!("trunk.{}", self.layers.len())
    }

    fn conv(&mut self, spec: ConvSpec) {
        let c = Conv::with_spec(self.ctx, &self.name(), self.shape, spec, self.train);
        self.shape = c.out_shape;
        self.layers.push(Layer::Conv(Box::new(c)));
    }

    fn max2(&mut self) {
        let m = MaxPool::new(self.ctx, self.shape, PoolSpec::half());
        self.shape = m.out_shape;
        self.layers.push(Layer::Max(m));
    }

    /// Halve the height only, at the frame width.
    fn pool_height(&mut self, to: u32) {
        assert_eq!(self.shape.w, self.frames, "height pooling happens at the frame width");
        let a = AvgPool::new(self.ctx, self.shape, to, self.frames);
        self.shape = a.out_shape;
        self.layers.push(Layer::Avg(a));
    }

    fn cx(&mut self) {
        let b = CXBlock::new(self.ctx, &self.name(), self.shape, CxSpec::new(), self.train);
        self.layers.push(Layer::Cx(Box::new(b)));
    }

    /// The sequence context head: at the frame resolution (height 1), 3x3 convs
    /// dilated 1, 2 and 4 widen each frame's view by 14 frames on either side,
    /// so a frame can tell one wide character from two narrow ones before the
    /// classifier decides (what a BiLSTM does in a CRNN, as convolutions).
    /// `separable` makes each one depthwise then pointwise, for the family
    /// whose point is its size.
    fn context(&mut self, act: Act, separable: bool) {
        assert_eq!(self.shape.h, 1, "the context head runs at height 1");
        for d in [1, 2, 4] {
            if separable {
                self.conv(ConvSpec::depthwise(self.shape.c, 3, 1, d, act).with_dilation(d));
                self.conv(ConvSpec::relu(self.shape.c, 1, 1, 0).with_act(act));
            } else {
                self.conv(ConvSpec::relu(self.shape.c, 3, 1, d).with_dilation(d).with_act(act));
            }
        }
    }

    /// Depthwise 3x3 (stride `s`) then pointwise to `cout`, both BN + hard-swish.
    fn dwsep(&mut self, cout: u32, s: u32) {
        self.conv(ConvSpec::depthwise(self.shape.c, 3, s, 1, Act::HardSwish));
        self.conv(ConvSpec::relu(cout, 1, 1, 0).with_act(Act::HardSwish));
    }
}

impl Net {
    /// Build `cfg`'s graph for batches of `batch` lines.
    pub fn build(ctx: &Ctx, cfg: &TextRecConfig, batch: u32, train: bool) -> Net {
        let in_shape = Shape::new(batch, 3, cfg.height, cfg.width);
        let mut b = Builder { ctx, train, layers: Vec::new(), shape: in_shape, frames: cfg.frames() };
        let c = cfg.base;
        let h = cfg.height / TextRecConfig::STRIDE;
        match cfg.arch {
            Arch::Crnn => {
                b.conv(ConvSpec::relu(c, 3, 1, 1));
                b.max2();
                b.conv(ConvSpec::relu(2 * c, 3, 1, 1));
                b.max2();
                b.conv(ConvSpec::relu(4 * c, 3, 1, 1));
                b.conv(ConvSpec::relu(4 * c, 3, 1, 1));
                b.pool_height(h / 2);
                b.conv(ConvSpec::relu(8 * c, 3, 1, 1));
                b.conv(ConvSpec::relu(8 * c, 3, 1, 1));
                b.pool_height(1);
                b.conv(ConvSpec::relu(8 * c, 1, 1, 0));
                // No context head: with one (three ReLU convs dilated 1, 2, 4) the crnn stopped fitting its
                // training lines (CTC loss 8.8, 0.3% of real development crops read exactly); without it the
                // same run reads 89.5% at loss 0.33. Its 3x3 trunk already spans several frames.
            }
            Arch::Mixer => {
                b.conv(ConvSpec::relu(c, 4, 4, 0).with_act(Act::GeluErf));
                b.cx();
                b.cx();
                b.pool_height(h / 2);
                b.conv(ConvSpec::relu(2 * c, 1, 1, 0).with_act(Act::GeluErf));
                b.cx();
                b.cx();
                b.pool_height(1);
                b.cx();
                b.context(Act::GeluErf, false);
            }
            Arch::Lcnet => {
                b.conv(ConvSpec::relu(c, 3, 2, 1).with_act(Act::HardSwish));
                b.dwsep(2 * c, 1);
                b.dwsep(4 * c, 2);
                b.dwsep(4 * c, 1);
                b.dwsep(8 * c, 1);
                b.pool_height(h / 2);
                b.dwsep(8 * c, 1);
                b.dwsep(8 * c, 1);
                b.dwsep(16 * c, 1);
                b.pool_height(1);
                b.context(Act::HardSwish, true);
            }
        }
        // The classifier: a biased 1x1 conv, no norm, no activation.
        b.conv(ConvSpec { cout: cfg.classes(), k: 1, stride: 1, pad: 0, groups: 1, dilation: 1, norm: Norm::None, act: Act::None, bias: true });
        assert_eq!((b.shape.h, b.shape.w, b.shape.c), (1, cfg.frames(), cfg.classes()), "the trunk must end at 1 x T x K");
        let d_in = b
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let input = if i == 0 { in_shape } else { b.layers[i - 1].out_shape() };
                (i > 0 && matches!(l, Layer::Conv(_) | Layer::Cx(_))).then(|| ctx.act(input.numel()))
            })
            .collect();
        Net { in_shape, layers: b.layers, d_in }
    }

    /// Every parameter in graph order.
    pub fn param_list(&self) -> Vec<(String, usize)> {
        self.layers.iter().flat_map(Layer::param_list).collect()
    }

    /// Fresh weights: He-normal convs, a small classifier, unit norms, a
    /// LayerScale of 0.1. Deterministic for `seed`.
    pub fn init_weights(&self, seed: u64) -> HashMap<String, Vec<f32>> {
        let mut rng = data::rng::Rng::new(seed);
        let mut out = HashMap::new();
        let last = self.layers.len() - 1;
        let conv = |c: &Conv, classifier: bool, out: &mut HashMap<String, Vec<f32>>, rng: &mut data::rng::Rng| {
            let fan_in = (c.in_shape.c / c.spec.groups * c.spec.k * c.spec.k) as f64;
            let std = if classifier { 0.01 } else { (2.0 / fan_in).sqrt() };
            for (name, n) in c.param_list() {
                let names = c.names();
                let v = if name == names.weight {
                    (0..n).map(|_| (std * rng.next_gaussian()) as f32).collect()
                } else if name == names.gamma || name == names.run_var {
                    vec![1.0; n]
                } else {
                    vec![0.0; n]
                };
                out.insert(name, v);
            }
        };
        for (i, l) in self.layers.iter().enumerate() {
            match l {
                Layer::Conv(c) => conv(c, i == last, &mut out, &mut rng),
                Layer::Cx(x) => {
                    for c in [&x.dwconv, &x.pwconv1, &x.pwconv2] {
                        conv(c, false, &mut out, &mut rng);
                    }
                    for (name, n) in x.param_list() {
                        out.entry(name.clone()).or_insert_with(|| if name.ends_with(".norm.weight") { vec![1.0; n] } else if name.ends_with(".gamma") { vec![0.1; n] } else { vec![0.0; n] });
                    }
                }
                Layer::Max(_) | Layer::Avg(_) => {}
            }
        }
        out
    }

    pub fn set_eval(&self, eval: bool) {
        for l in &self.layers {
            l.set_eval(eval);
        }
    }

    /// Keep what `policy` names of the forward: every normed unit's intermediates
    /// ([`SavedPolicy::Keep`]), or only its input, the intermediates rebuilt
    /// before its backward ([`SavedPolicy::Recompute`]). A recognizer has no
    /// residual stream to hold narrow, so a narrow saved format is refused.
    pub fn set_saved_policy(&self, policy: SavedPolicy) -> Result<(), String> {
        if let SavedPolicy::Quantized(format) = policy {
            return Err(format!("textrec recomputes its units' intermediates from their f32 inputs; {format:?} saved boundaries do not apply"));
        }
        for l in &self.layers {
            if let Layer::Conv(c) = l {
                c.set_recompute(policy.recomputes());
            }
        }
        Ok(())
    }

    /// Accumulate BatchNorm running statistics during training forwards.
    pub fn set_update_running(&self, on: bool) {
        for l in &self.layers {
            if let Layer::Conv(c) = l {
                c.set_update_running(on);
            }
        }
    }

    /// `[N, K, 1, T]` logits after [`Self::forward`].
    pub fn logits(&self) -> &DeviceBuffer {
        self.layers.last().expect("a net has layers").out()
    }

    /// The classifier: its weight's name (`[K, C]`, a 1x1 conv) and its input
    /// (`[N, C, 1, T]` after [`Self::forward`], one `C`-wide row per frame).
    pub fn readout(&self) -> (&str, &DeviceBuffer, u32) {
        let n = self.layers.len();
        let Layer::Conv(c) = &self.layers[n - 1] else { unreachable!("the classifier is a conv") };
        let input = &self.layers[n - 2];
        (c.names_weight(), input.out(), input.out_shape().c)
    }

    pub fn forward(&self, ctx: &Ctx, ps: &ParamStore, image: &DeviceBuffer) {
        for (i, l) in self.layers.iter().enumerate() {
            let x = if i == 0 { image } else { self.layers[i - 1].out() };
            l.forward(ctx, ps, x);
        }
    }

    /// Backpropagate `d_logits` (the gradient wrt [`Self::logits`]) to every
    /// parameter; parameter gradients accumulate in `ps`.
    pub fn backward(&self, ctx: &Ctx, ps: &ParamStore, image: &DeviceBuffer, d_logits: &DeviceBuffer) {
        let mut d_out = d_logits.clone();
        for i in (0..self.layers.len()).rev() {
            let x = if i == 0 { image } else { self.layers[i - 1].out() };
            match (&self.layers[i], &self.d_in[i]) {
                (Layer::Conv(c), Some(d_in)) => {
                    c.backward(ctx, ps, x, &d_out, d_in);
                    d_out = d_in.clone();
                }
                (Layer::Conv(c), None) => c.backward_params(ctx, ps, x, &d_out),
                (Layer::Cx(b), Some(d_in)) => {
                    b.backward(ctx, ps, x, &d_out, d_in);
                    d_out = d_in.clone();
                }
                (Layer::Max(m), _) => {
                    m.backward(ctx, &d_out);
                    d_out = m.d_in().clone();
                }
                (Layer::Avg(a), _) => {
                    a.backward(ctx, &d_out);
                    d_out = a.d_in().clone();
                }
                (Layer::Cx(_), None) => unreachable!("a ConvNeXt block is never the first layer"),
            }
        }
    }
}
