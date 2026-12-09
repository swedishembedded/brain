// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements test fixtures for promptable segmentation models for its clients. If your team needs
// expertise in exercising every structural path of a segmentation model at a size a test can afford, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The small SAM 2 the crate's tests build without a checkpoint: a config with every structural feature of the real
//! model at toy sizes, deterministic weights for it, and the mask-decoder trainer over them.

use std::collections::HashMap;

use gpu_core::Gpu;
use sam2::import::manifest_for;
use sam2::train::{FrozenEncode, MaskDecoderTrainer, MaskTargets};
use sam2::{Sam2Config, Scope, Tensors};

/// A small SAM 2 with every structural feature of the real one: a four-stage windowed trunk and, in the decoder, the
/// first layer without positional add, both cross-attention directions, the upscaling tail, the hypernetwork dot
/// product and both heads.
pub(crate) fn config() -> Sam2Config {
    let mut cfg = Sam2Config::hiera_tiny();
    cfg.image_size = 64;
    cfg.backbone_stride = 16;
    cfg.embed_dim = 8;
    cfg.num_heads = 1;
    cfg.stages = vec![1, 1, 1, 1];
    cfg.global_att_blocks = vec![];
    cfg.window_spec = vec![2, 2, 2, 2];
    cfg.window_pos_embed_bkg_spatial_size = (2, 2);
    cfg.mlp_ratio = 2;
    cfg.backbone_channel_list = vec![64, 32, 16, 8];
    cfg.d_model = 32;
    cfg.transformer_depth = 3;
    cfg.transformer_heads = 4;
    cfg.transformer_mlp_dim = 24;
    cfg.iou_head_hidden_dim = 12;
    cfg.pos_sine_num_pos_feats = 16;
    cfg.mask_in_chans = 8;
    cfg
}

/// Deterministic pseudo-random values in `[-1, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| scale * self.next()).collect()
    }
}

/// Every tensor `scope` loads, gains near one and the rest small, from a fixed stream.
pub(crate) fn weights(cfg: &Sam2Config, scope: Scope) -> Tensors {
    let mut rng = Lcg(7);
    let mut t: Tensors = HashMap::new();
    let mut manifest = manifest_for(cfg, scope);
    manifest.push(("no_mem_embed".into(), vec![1, cfg.d_model as usize]));
    for (name, shape) in manifest {
        let n: usize = shape.iter().product();
        let gain = shape.len() == 1 && name.ends_with(".weight");
        let data = (0..n).map(|_| if gain { 1.0 + 0.1 * rng.next() } else { 0.3 * rng.next() }).collect();
        t.insert(name, (shape, data));
    }
    t
}

/// The mask-decoder trainer over [`config`], fed a fixed frozen encode and fixed targets.
pub(crate) fn trainer(gpu: Gpu) -> MaskDecoderTrainer {
    let cfg = config();
    let weights = weights(&cfg, Scope::Image);
    let d = cfg.d_model as usize;
    let side = cfg.image_embedding_size() as usize;
    let n_img = side * side;
    let nmt = cfg.num_mask_tokens() as usize;
    let hi = 16 * n_img;
    let n_sparse = 2u32;
    let mut rng = Lcg(99);
    let enc = FrozenEncode {
        image_embed: gpu.storage_init("rc_img", &rng.vec(d * n_img, 1.0)),
        high_res: [
            gpu.storage_init("rc_hr0", &rng.vec((d / 8) * 16 * n_img, 1.0)),
            gpu.storage_init("rc_hr1", &rng.vec((d / 4) * 4 * n_img, 1.0)),
        ],
        dense_pe: gpu.storage_init("rc_pe", &rng.vec(d * n_img, 1.0)),
        sparse: gpu.storage_init("rc_sparse", &rng.vec(n_sparse as usize * d, 1.0)),
        n_sparse,
    };
    let gt: Vec<f32> = (0..nmt * hi).map(|i| if (i % hi * 3 + i % 5) % 7 < 3 { 1.0 } else { 0.0 }).collect();
    let ious: Vec<f32> = (0..nmt).map(|_| rng.next().abs()).collect();
    let mask_w = vec![1.0f32; nmt];
    let tgt = MaskTargets {
        masks: gpu.storage_init("rc_gt", &gt),
        ious: gpu.storage_init("rc_iou", &ious),
        obj: gpu.storage_init("rc_obj", &[1.0f32]),
        mask_w: gpu.storage_init("rc_mw", &mask_w),
        w_focal: 20.0,
        w_dice: 1.0,
        w_iou: 1.0,
        w_class: 1.0,
        focal_alpha: 0.25,
        focal_gamma: 2.0,
        mask_w_host: mask_w,
    };
    MaskDecoderTrainer::new(gpu, cfg, &weights, enc, tgt)
}
