// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for letting served language models read pictures and video exactly as their
// reference implementation does, for its clients. If your team needs expertise in multimodal model porting and
// inference engineering then you can procure our services by sending an email to info@swedishembedded.com.

//! Images and video for the Qwen4 decoder: the vision tower, the processor's token-space work and the three-axis
//! rotary positions of the rows that stand in for the placeholder tokens.
//!
//! The tower is `qwen3vl`'s encoder and patch merger unchanged (the same 27-block ViT of 1152 features with 2D rotary
//! attention, learned position embeddings resampled onto the grid and the 2x2 merger; here the merger projects to the
//! decoder width and no DeepStack layer taps feed the text), over the checkpoint's own `model.visual.*` tensors.
//!
//! - [`VisionSpec`]: the tower's configuration, the image and video processors' geometry and the marker token ids.
//! - [`VisionTower`]: pixels to decoder rows. A clip is its temporal groups through the image tower one after the
//!   other: each group of `temporal_patch_size` frames is one image's worth of patches, attending within itself and
//!   resampling the position table to its own grid, which is what the reference's per-frame `cu_seqlens` and repeated
//!   position table amount to.
//! - [`expand_placeholders`]: the processor's expansion of each single placeholder of the chat encoding into the run of
//!   tokens its rows occupy (a video group gets its timestamp text and its own start and end markers).
//! - [`rope_positions`] and [`rope_table`]: the positions `get_rope_index` gives every token (an image or a video
//!   group of `h x w` merged rows spans `max(h, w)` positions) and the interleaved rotary rows the QSA layers read.
//! - [`splice_rows`]: the rows replace the embeddings at the placeholder positions, in order.
//!
//! The tokens a decoder reads are the expanded ids: the per-layer embedding hashes the placeholder ids at the rows
//! that carry vision features, as the reference does.

use std::path::Path;

use data::qwen_tokenizer::QwenBpe;
use gpu_core::Gpu;
use imaging::pixels::Rgb8;
use model::rope_table::RopeTable;
use qwen3vl::config::VisionConfig as TowerConfig;
use qwen3vl::encoder::{vision_pipelines, PatchMerger, VisionEncoder};
use qwen3vl::mrope::{get_rope_index_multi, mrope_tables};
use qwen3vl::preprocess::ImageGeometry;

use crate::config::{Qwen4Config, TextConfig};

/// The kernels the tower's device must hold.
#[must_use]
pub fn pipelines() -> &'static [(&'static str, &'static str)] {
    vision_pipelines()
}

/// The ids of the placeholder and marker tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionTokens {
    pub image: u32,
    pub video: u32,
    pub start: u32,
    pub end: u32,
}

impl VisionTokens {
    pub fn from_config(cfg: &Qwen4Config) -> Result<VisionTokens, String> {
        let id = |name: &str, v: Option<usize>| v.and_then(|v| u32::try_from(v).ok()).ok_or_else(|| format!("qwen4exp: config.json has no {name}"));
        Ok(VisionTokens {
            image: id("image_token_id", cfg.image_token_id)?,
            video: id("video_token_id", cfg.video_token_id)?,
            start: id("vision_start_token_id", cfg.vision_start_token_id)?,
            end: id("vision_end_token_id", cfg.vision_end_token_id)?,
        })
    }
}

/// Everything that fixes what the tower sees and how the prompt expands, read without loading any weights.
#[derive(Clone, Debug)]
pub struct VisionSpec {
    pub tower: TowerConfig,
    /// The image processor's size bounds, normalization and patch geometry (`preprocessor_config.json`).
    pub image: ImageGeometry,
    /// The video processor's (`video_preprocessor_config.json`): the same patch geometry, other size bounds.
    pub video: ImageGeometry,
    pub tokens: VisionTokens,
}

impl VisionSpec {
    /// The spec of the release in `dir` (`preprocessor_config.json` and `video_preprocessor_config.json` beside the
    /// weights) for `cfg`. The processors must agree with the tower on patch, merge and temporal sizes, since the
    /// pixels they pack are what the patch embedding reads.
    pub fn read(dir: &Path, cfg: &Qwen4Config) -> Result<VisionSpec, String> {
        let v = cfg.vision.as_ref().ok_or("qwen4exp: the configuration has no vision tower")?;
        if !v.deepstack_visual_indexes.is_empty() {
            return Err("qwen4exp: the vision tower feeds no DeepStack layers in any known release".into());
        }
        let n = |x: usize| u32::try_from(x).map_err(|_| "qwen4exp: a vision dimension does not fit 32 bits".to_string());
        let tower = TowerConfig {
            depth: n(v.depth)?,
            hidden: n(v.hidden_size)?,
            num_heads: n(v.num_heads)?,
            intermediate: n(v.intermediate_size)?,
            patch_size: n(v.patch_size)?,
            temporal_patch_size: n(v.temporal_patch_size)?,
            spatial_merge_size: n(v.spatial_merge_size)?,
            num_position_embeddings: n(v.num_position_embeddings)?,
            out_hidden_size: n(v.out_hidden_size)?,
            in_channels: n(v.in_channels)?,
            deepstack_indexes: Vec::new(),
            tokens_per_second: 2,
        };
        let geometry = |file: &str| -> Result<ImageGeometry, String> {
            let bytes = std::fs::read(dir.join(file)).map_err(|e| format!("{}: {e}", dir.join(file).display()))?;
            let json = serde_json::from_slice(&bytes).map_err(|e| format!("{file}: {e}"))?;
            let g = ImageGeometry::from_json(&json)?;
            if (g.patch_size, g.merge_size, g.temporal_patch_size) != (tower.patch_size, tower.spatial_merge_size, tower.temporal_patch_size) {
                return Err(format!("{file}: patch, merge and temporal sizes disagree with config.json's vision_config"));
            }
            Ok(g)
        };
        Ok(VisionSpec { image: geometry("preprocessor_config.json")?, video: geometry("video_preprocessor_config.json")?, tokens: VisionTokens::from_config(cfg)?, tower })
    }

    /// Decoder rows an image or a video's temporal group of `h x w` patches becomes.
    pub fn rows_per_group(&self, h: u32, w: u32) -> u32 {
        h * w / (self.tower.spatial_merge_size * self.tower.spatial_merge_size)
    }
}

/// The rows an image or a clip became, and the patch grid they came from.
pub struct VisualRows {
    /// `[rows, out_hidden_size]`, in the raster order of the merged grid, temporal group after temporal group.
    pub rows: Vec<f32>,
    /// `(temporal groups, patch rows, patch columns)`: what the processor reports as `grid_thw`.
    pub grid_thw: [u32; 3],
}

/// The tower and its merger with the weights on a device.
pub struct VisionTower {
    gpu: Gpu,
    encoder: VisionEncoder,
    merger: PatchMerger,
    spec: VisionSpec,
}

impl VisionTower {
    /// Open the tower of the release in `dir` onto `gpu`, whose pipeline list must hold [`pipelines`]. Every
    /// `model.visual.*` tensor must be one the configuration derives and every one it derives must be there.
    pub fn open(dir: &Path, cfg: &Qwen4Config, gpu: Gpu) -> Result<VisionTower, String> {
        let spec = VisionSpec::read(dir, cfg)?;
        let reader = crate::import::open_vision_dir(dir, cfg).map_err(|e| e.to_string())?;
        let weights = qwen3vl::import::load_vision(&reader, &spec.tower)?;
        let encoder = VisionEncoder::new(&gpu, spec.tower.clone(), &weights.vision);
        let merger = PatchMerger::new(&gpu, &weights.merger, spec.tower.hidden, spec.tower.spatial_merge_size, spec.tower.out_hidden_size, false);
        Ok(VisionTower { gpu, encoder, merger, spec })
    }

    pub fn spec(&self) -> &VisionSpec {
        &self.spec
    }

    /// An image through the processor's resize, normalization and patching, then the tower.
    pub fn encode_image(&self, img: &Rgb8) -> VisualRows {
        let p = self.spec.image.patches(img);
        let (gh, gw) = (p.h_bar / self.spec.image.patch_size, p.w_bar / self.spec.image.patch_size);
        let grid_thw = [1, gh, gw];
        VisualRows { rows: self.encode(grid_thw, &p.pixels, &[]).0, grid_thw }
    }

    /// A clip's frames (already sampled, all one size) through the video processor, then the tower.
    pub fn encode_video(&self, frames: &[&Rgb8]) -> VisualRows {
        let p = self.spec.video.video_patches(frames);
        let (gh, gw) = (p.h_bar / self.spec.video.patch_size, p.w_bar / self.spec.video.patch_size);
        let grid_thw = [p.grid_t, gh, gw];
        VisualRows { rows: self.encode(grid_thw, &p.pixels, &[]).0, grid_thw }
    }

    /// The decoder rows of `pixels` (`[t * h * w, patch_vec]`, the processor's patches of a `grid_thw` grid), and the
    /// output of each block in `taps` (`[t * h * w, hidden]`).
    pub fn encode(&self, grid_thw: [u32; 3], pixels: &[f32], taps: &[u32]) -> (Vec<f32>, Vec<Vec<f32>>) {
        let [t, gh, gw] = grid_thw;
        let per_group = (gh * gw) as usize * self.spec.tower.patch_vec_dim() as usize;
        assert_eq!(pixels.len(), t as usize * per_group, "pixels must be [t * h * w, patch_vec]");
        let mut features = Vec::with_capacity(t as usize * (gh * gw * self.spec.tower.hidden) as usize);
        let mut tapped = vec![Vec::new(); taps.len()];
        for group in pixels.chunks_exact(per_group) {
            let (out, block_taps) = self.encoder.encode_with_taps(&self.gpu, gh, gw, group, taps);
            features.extend(out);
            for (all, one) in tapped.iter_mut().zip(block_taps) {
                all.extend(one);
            }
        }
        (self.merger.merge(&self.gpu, &features, t * gh * gw), tapped)
    }
}

/// A clip's place in a prompt: its grid and the time of each temporal group.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoPlacement {
    pub grid_thw: [u32; 3],
    /// One per temporal group ([`video_timestamps`]).
    pub timestamps_s: Vec<f64>,
}

/// The time written before each temporal group of a clip sampled at frames `frame_indices` of a video of `fps`: the
/// indices are padded by their last to a whole number of groups of `temporal_patch_size`, and a group is stamped with
/// the mean of its first and last frame times.
pub fn video_timestamps(frame_indices: &[u64], fps: f64, temporal_patch_size: u32) -> Vec<f64> {
    let group = temporal_patch_size as usize;
    let mut indices = frame_indices.to_vec();
    if let Some(&last) = indices.last() {
        indices.resize(indices.len().div_ceil(group) * group, last);
    }
    let time = |i: usize| indices[i] as f64 / fps;
    (0..indices.len()).step_by(group).map(|i| (time(i) + time(i + group - 1)) / 2.0).collect()
}

/// The ids the processor expands each single placeholder of the chat encoding into: an image pad becomes one pad per
/// row; a video pad becomes, per temporal group, `<S seconds>`, the start marker, one pad per row and the end marker
/// (inside the markers the chat template wrote around the video). `images` and `videos` are in prompt order, one
/// per placeholder, and the counts must agree exactly.
pub fn expand_placeholders(tok: &QwenBpe, tokens: &VisionTokens, spec: &VisionSpec, ids: &[u32], images: &[[u32; 3]], videos: &[VideoPlacement]) -> Result<Vec<u32>, String> {
    let (n_images, n_videos) = (ids.iter().filter(|&&t| t == tokens.image).count(), ids.iter().filter(|&&t| t == tokens.video).count());
    if (n_images, n_videos) != (images.len(), videos.len()) {
        return Err(format!("the prompt holds {n_images} image and {n_videos} video placeholders for {} images and {} videos", images.len(), videos.len()));
    }
    let (mut next_image, mut next_video) = (images.iter(), videos.iter());
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        if id == tokens.image {
            let [t, h, w] = *next_image.next().expect("counted above");
            out.resize(out.len() + (t * spec.rows_per_group(h, w)) as usize, tokens.image);
        } else if id == tokens.video {
            let v = next_video.next().expect("counted above");
            let [t, h, w] = v.grid_thw;
            if v.timestamps_s.len() != t as usize {
                return Err(format!("a clip of {t} temporal groups with {} timestamps", v.timestamps_s.len()));
            }
            for seconds in &v.timestamps_s {
                out.extend(tok.encode_literal(&format!("<{seconds:.1} seconds>")));
                out.push(tokens.start);
                out.resize(out.len() + spec.rows_per_group(h, w) as usize, tokens.video);
                out.push(tokens.end);
            }
        } else {
            out.push(id);
        }
    }
    Ok(out)
}

/// The three-axis position of every token of `ids`, the reference's `get_rope_index`: text advances all three axes
/// together; each image, and each temporal group of a clip, is a `1 x h x w` grid of merged rows anchored at the
/// running position, after which the running position advances by `max(h, w)`. `images` and `videos` are the
/// `grid_thw` of each, in prompt order; every run of placeholders must be exactly one grid's rows.
pub fn rope_positions(tokens: &VisionTokens, merge: u32, ids: &[u32], images: &[[u32; 3]], videos: &[[u32; 3]]) -> Result<Vec<[u32; 3]>, String> {
    let merged = |grids: &[[u32; 3]], split_time: bool| -> Vec<(u32, u32, u32)> {
        grids.iter().flat_map(|&[t, h, w]| if split_time { vec![(1, h / merge, w / merge); t as usize] } else { vec![(t, h / merge, w / merge)] }).collect()
    };
    let (image_grids, video_grids) = (merged(images, false), merged(videos, true));
    for (placeholder, grids, what) in [(tokens.image, &image_grids, "image"), (tokens.video, &video_grids, "video group")] {
        let runs: Vec<usize> = data::chat::token_runs(ids, placeholder);
        let want: Vec<usize> = grids.iter().map(|&(t, h, w)| (t * h * w) as usize).collect();
        if runs != want {
            return Err(format!("the {what} placeholder runs {runs:?} are not the grids' rows {want:?}"));
        }
    }
    Ok(get_rope_index_multi(ids, &[(tokens.image, &image_grids), (tokens.video, &video_grids)]))
}

/// The interleaved rotary rows `[positions.len(), rotary_dim / 2]` of three-axis `positions`, in the table form the QSA
/// layers read (`Qwen4Model::forward_embedded`). The release interleaves the sections (`mrope_interleaved`).
pub fn rope_table(text: &TextConfig, positions: &[[u32; 3]]) -> Result<RopeTable, String> {
    if !text.rope.mrope_interleaved {
        return Err("qwen4exp: only interleaved multi-axis rotary positions are implemented".into());
    }
    let [t, h, w] = text.rope.mrope_section.map(|s| s as u32);
    let (cos, sin) = mrope_tables(positions, [t, h, w], text.rotary_dim() as u32, text.rope.theta as f32);
    Ok(RopeTable { cos, sin, half: text.rotary_dim() / 2, t: positions.len() })
}

/// Replace the rows of `embedded` (`[ids.len(), width]`) at the positions of each placeholder with its features, in
/// order. A placeholder's count of positions must equal its rows exactly.
pub fn splice_rows(embedded: &mut [f32], width: usize, ids: &[u32], features: &[(u32, &[f32])]) -> Result<(), String> {
    if embedded.len() != ids.len() * width {
        return Err(format!("{} embedding values for {} tokens of width {width}", embedded.len(), ids.len()));
    }
    for &(placeholder, rows) in features {
        let positions: Vec<usize> = (0..ids.len()).filter(|&i| ids[i] == placeholder).collect();
        if positions.len() * width != rows.len() {
            return Err(format!("{} placeholder positions for {} feature rows of token {placeholder}", positions.len(), rows.len() / width.max(1)));
        }
        for (&i, row) in positions.iter().zip(rows.chunks_exact(width)) {
            embedded[i * width..(i + 1) * width].copy_from_slice(row);
        }
    }
    Ok(())
}
