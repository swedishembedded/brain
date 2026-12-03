// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reading text in images with
// recognizers trained on a client's own data for its clients. If your team
// needs expertise in OCR model training and deployment then you can procure
// our services by sending an email to info@swedishembedded.com.

//! A text recognizer on a device: its graph, weights, optimizer and CTC loss,
//! for one batch size.

use std::collections::HashMap;
use std::sync::OnceLock;

use gpu_core::{DeviceBuffer, Gpu};
use model::ctc::{self, CtcLoss, Decoded};
use optim::Optim;
use paramstore::ParamStore;
use vision::{ConvKernelIds, Ctx};

use crate::config::TextRecConfig;
use crate::net::Net;

/// Every kernel the recognizers dispatch, resolved by name.
pub const PIPELINES: &[(&str, &str)] = &[
    ("conv2d", kernels::CONV2D),
    ("conv2d_dx", kernels::CONV2D_DX),
    ("conv2d_dw", kernels::CONV2D_DW),
    ("conv2d_gd", kernels::CONV2D_GD),
    ("conv2d_gd_reg", kernels::CONV2D_GD_REG),
    ("conv2d_gd_dx", kernels::CONV2D_GD_DX),
    ("conv2d_gd_dw", kernels::CONV2D_GD_DW),
    ("conv_bias", kernels::CONV_BIAS),
    ("conv_bias_reg", kernels::CONV_BIAS_REG),
    ("bias_grad", kernels::BIAS_GRAD),
    ("add_chan_inplace", kernels::ADD_CHAN_INPLACE),
    ("conv_act", kernels::CONV_ACT),
    ("conv_act_reg", kernels::CONV_ACT_REG),
    ("conv_act_tiled", kernels::CONV_ACT_TILED),
    ("im2col", kernels::IM2COL),
    ("matmul_reg3", kernels::MATMUL_REG3),
    ("conv_epilogue", kernels::CONV_EPILOGUE),
    ("bn_stats", kernels::BN_STATS),
    ("bn_running", kernels::BN_RUNNING),
    ("bn_train", kernels::BN_TRAIN),
    ("bn_eval", kernels::BN_EVAL),
    ("bn_dstats", kernels::BN_DSTATS),
    ("bn_dx", kernels::BN_DX),
    ("bn_dgamma", kernels::BN_DGAMMA),
    ("bn_dbeta", kernels::BN_DBETA),
    ("bn_pack", kernels::BN_PACK),
    ("bn_dparams", kernels::BN_DPARAMS),
    ("leaky_relu", kernels::LEAKY_RELU),
    ("leaky_relu_bwd", kernels::LEAKY_RELU_BWD),
    ("hardswish", kernels::HARDSWISH),
    ("hardswish_bwd", kernels::HARDSWISH_BWD),
    ("gelu_erf", kernels::GELU_ERF),
    ("gelu_erf_bwd", kernels::GELU_ERF_BWD),
    ("layernorm", kernels::LAYERNORM),
    ("layernorm2d", kernels::LAYERNORM2D),
    ("ln_stats", kernels::LN_STATS),
    ("layernorm_dx", kernels::LAYERNORM_DX),
    ("layernorm_dgamma", kernels::LAYERNORM_DGAMMA),
    ("layernorm_dbeta", kernels::LAYERNORM_DBETA),
    ("layernorm_dgamma_part", kernels::LAYERNORM_DGAMMA_PART),
    ("bias_grad_part", kernels::BIAS_GRAD_PART),
    ("bias_grad_final", kernels::BIAS_GRAD_FINAL),
    ("nchw_nlc", kernels::NCHW_NLC),
    ("nlc_nchw", kernels::NLC_NCHW),
    ("scale_chan", kernels::SCALE_CHAN),
    ("scale_chan_dg", kernels::SCALE_CHAN_DG),
    ("maxpool2d", kernels::MAXPOOL2D),
    ("maxpool2d_dx", kernels::MAXPOOL2D_DX),
    ("avgpool2d", kernels::AVGPOOL2D),
    ("avgpool2d_dx", kernels::AVGPOOL2D_DX),
    ("add2", kernels::ADD2),
    ("add_inplace", kernels::ADD_INPLACE),
    ("ctc_loss", kernels::CTC_LOSS),
    ("adamw", kernels::ADAMW),
    ("gradnorm_sq", kernels::GRADNORM_SQ),
    ("grad_scale", kernels::GRAD_SCALE),
    ("clip_coef", kernels::CLIP_COEF),
    ("grad_scale_buf", kernels::GRAD_SCALE_BUF),
    ("gradnorm_part", kernels::GRADNORM_PART),
    ("clip_coef_wg", kernels::CLIP_COEF_WG),
];

/// The conv blocks' kernel ids against [`PIPELINES`].
pub fn ids() -> &'static ConvKernelIds {
    static IDS: OnceLock<ConvKernelIds> = OnceLock::new();
    IDS.get_or_init(|| ConvKernelIds::resolve(PIPELINES))
}

fn optim() -> Optim {
    let k = |n: &str| PIPELINES.iter().position(|(m, _)| *m == n).expect("optimizer kernel registered");
    Optim::new(k("adamw"), k("gradnorm_sq"), k("grad_scale"), k("clip_coef"), k("grad_scale_buf"))
}

/// The device the recognizer runs on: the one `--device`/`--backend` chose, or
/// the CPU when nothing was chosen.
pub fn device() -> Gpu {
    if gpu_core::backend_selected() {
        Gpu::new(&optim::with_moment_kernels(PIPELINES))
    } else {
        Gpu::new_cpu(PIPELINES)
    }
}

/// A recognizer for batches of `batch` lines.
pub struct TextRec {
    pub gpu: Gpu,
    pub cfg: TextRecConfig,
    pub batch: u32,
    pub net: Net,
    pub ps: ParamStore,
    opt: Optim,
    image: DeviceBuffer,
    ctc: Option<CtcLoss>,
}

impl TextRec {
    /// Build on `gpu` with weights `init` (missing tensors are an error).
    pub fn new(gpu: Gpu, cfg: TextRecConfig, batch: u32, init: Option<&HashMap<String, Vec<f32>>>, seed: u64, train: bool) -> Result<TextRec, String> {
        cfg.validate()?;
        if batch == 0 {
            return Err("batch must be at least 1".into());
        }
        let ctx = Ctx::new(&gpu, ids());
        let net = Net::build(&ctx, &cfg, batch, train);
        let params = net.param_list();
        let fresh;
        let init = match init {
            Some(w) => {
                if let Some((name, _)) = params.iter().find(|(n, len)| w.get(n).map(Vec::len) != Some(*len)) {
                    return Err(format!("checkpoint lacks tensor {name} of the {} recognizer, or holds it at another size", cfg.arch.name()));
                }
                w
            }
            None => {
                fresh = net.init_weights(seed);
                &fresh
            }
        };
        let ps = ParamStore::new(&gpu, params, init);
        let image = gpu.storage(net.in_shape.numel() as u64);
        let ctc = if train { Some(CtcLoss::new(&gpu, batch, cfg.frames(), cfg.classes(), cfg.max_label(), true)?) } else { None };
        net.set_eval(!train);
        net.set_update_running(train);
        Ok(TextRec { opt: optim(), gpu, cfg, batch, net, ps, image, ctc })
    }

    /// Read a checkpoint written by [`Self::save`].
    pub fn load(gpu: Gpu, path: &str, batch: u32, train: bool) -> Result<TextRec, String> {
        let (cfg, w) = read_checkpoint(path)?;
        TextRec::new(gpu, cfg, batch, Some(&w), 0, train)
    }

    pub fn ctx(&self) -> Ctx<'_> {
        Ctx::new(&self.gpu, ids())
    }

    /// Upload `batch` CHW lines (`3 * height * width` floats each, `[0, 1]`).
    pub fn set_images(&self, chw: &[f32]) -> Result<(), String> {
        if chw.len() != self.net.in_shape.numel() as usize {
            return Err(format!("{} values for a batch of {} lines of {}x{}", chw.len(), self.batch, self.cfg.width, self.cfg.height));
        }
        self.gpu.write_f32(&self.image, chw);
        Ok(())
    }

    /// One optimizer step on the uploaded lines with `labels`: forward, CTC,
    /// backward, AdamW with gradient clipping at 5. Returns each line's loss
    /// (`-1` for a label the frames cannot align).
    pub fn train_step(&self, ctx: &Ctx, labels: &[Vec<u32>], step: u32, lr: f32, wd: f32) -> Result<Vec<f32>, String> {
        let ctc = self.ctc.as_ref().ok_or("this recognizer was built for inference")?;
        ctc.set_targets(&self.gpu, labels, &vec![self.cfg.frames(); labels.len()])?;
        self.ps.zero_grads(&self.gpu);
        self.net.forward(ctx, &self.ps, &self.image);
        self.gpu.submit(&[], &[ctc.step(&self.gpu, self.net.logits(), 1.0 / self.batch as f32)]);
        self.net.backward(ctx, &self.ps, &self.image, &ctc.grad);
        self.opt.step(&self.gpu, &self.ps, step, lr, wd, model::Adam::default(), Some(5.0), 1.0);
        let losses = self.gpu.read(&ctc.loss, self.batch as usize);
        if let Some(bad) = losses.iter().position(|v| !v.is_finite()) {
            return Err(format!("non-finite CTC loss on line {bad}"));
        }
        Ok(losses)
    }

    /// Run the forward on the uploaded lines, leaving the logits on the device.
    pub fn forward(&self, ctx: &Ctx) {
        self.net.forward(ctx, &self.ps, &self.image);
    }

    /// The `[N, K, T]` logits the last [`Self::forward`] left on the device.
    pub fn read_logits(&self) -> Vec<f32> {
        self.gpu.read(self.net.logits(), (self.batch * self.cfg.classes() * self.cfg.frames()) as usize)
    }

    /// The `[N, K, T]` logits of the uploaded lines.
    pub fn logits(&self, ctx: &Ctx) -> Vec<f32> {
        self.forward(ctx);
        self.read_logits()
    }

    /// Each frame's readout input and logits after [`Self::logits`], frame
    /// rows line by line: `([N * T, C], [N * T, K])`.
    pub fn readout_rows(&self, logits: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (_, input, c) = self.net.readout();
        let (n, t, k, c) = (self.batch as usize, self.cfg.frames() as usize, self.cfg.classes() as usize, c as usize);
        let features = self.gpu.read(input, n * c * t);
        let rows = |m: &[f32], w: usize| -> Vec<f32> { (0..n * t).flat_map(|r| (0..w).map(move |j| m[(r / t) * w * t + j * t + r % t])).collect() };
        (rows(&features, c), rows(logits, k))
    }

    /// The classifier's weight (`[K, C]`) and a replacement for it.
    pub fn readout_weight(&self) -> Vec<f32> {
        self.ps.read_weight(&self.gpu, self.net.readout().0)
    }

    pub fn set_readout_weight(&self, weight: &[f32]) -> Result<(), String> {
        let name = self.net.readout().0;
        if weight.len() != self.ps.numel(name) {
            return Err(format!("{} values for the {}-value readout", weight.len(), self.ps.numel(name)));
        }
        self.gpu.write_f32(self.ps.w(name), weight);
        Ok(())
    }

    /// Decode each line's `[K, T]` logits: greedy, or a prefix beam of `beam`
    /// when above 1.
    pub fn decode(&self, logits: &[f32], beam: usize) -> Vec<Decoded> {
        let (k, t) = (self.cfg.classes() as usize, self.cfg.frames() as usize);
        logits
            .chunks(k * t)
            .map(|m| {
                let tk: Vec<f32> = (0..t).flat_map(|ti| (0..k).map(move |ki| m[ki * t + ti])).collect();
                if beam > 1 {
                    ctc::beam(&tk, t, k, beam, &|_, _| true).swap_remove(0)
                } else {
                    ctc::greedy_decoded(&tk, t, k)
                }
            })
            .collect()
    }

    /// Decode one line's `[K, T]` logits under `grammar`: the best prefix-beam
    /// reading the grammar accepts, and whether one was found (otherwise the
    /// best unconstrained reading).
    pub fn decode_constrained(&self, line: &[f32], beam: usize, grammar: &crate::grammar::Grammar) -> Result<(Decoded, bool), String> {
        let (k, t) = (self.cfg.classes() as usize, self.cfg.frames() as usize);
        let charset = data::vision::Charset::new(&self.cfg.charset)?;
        let tk: Vec<f32> = (0..t).flat_map(|ti| (0..k).map(move |ki| line[ki * t + ti])).collect();
        // Each class's character, looked up once: the beam asks the grammar for every prefix and class of every frame.
        let chars: Vec<char> = (0..k as u32).map(|id| charset.decode(&[id]).chars().next().unwrap_or('\0')).collect();
        let allow = |prefix: &[u32], c: u32| grammar.allows_by(prefix.len(), |i| chars[prefix[i] as usize], chars[c as usize]);
        let beams = ctc::beam(&tk, t, k, beam.max(2), &allow);
        match beams.iter().position(|d| grammar.accepts(&charset.decode(&d.labels))) {
            Some(i) => Ok((beams[i].clone(), true)),
            None => Ok((ctc::beam(&tk, t, k, beam.max(1), &|_, _| true).swap_remove(0), false)),
        }
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> =
            self.ps.params.iter().map(|(name, n)| (name.clone(), vec![*n as u64], self.ps.read_weight(&self.gpu, name))).collect();
        let card = checkpoint::st::ModelCard::new(crate::caps::MODEL, "textrec");
        checkpoint::st::save_safetensors(path, &tensors, &self.cfg.to_json(), Some(&card)).map_err(|e| format!("writing {path}: {e}"))
    }
}

/// A checkpoint's config and tensors.
pub fn read_checkpoint(path: &str) -> Result<(TextRecConfig, HashMap<String, Vec<f32>>), String> {
    let reader = checkpoint::weightio::WeightReader::open(path).map_err(|e| format!("{path}: {e}"))?;
    let c = checkpoint::load_reader(&reader).map_err(|e| format!("{path}: {e}"))?;
    let cfg = TextRecConfig::from_json(&c.header["config"]).map_err(|e| format!("{path}: {e}"))?;
    Ok((cfg, c.into_by_role("")))
}
