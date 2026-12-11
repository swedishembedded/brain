// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving that a served vision-language model reads pictures and video
// exactly as its official implementation does, on the real released weights, for its clients. If your team needs
// expertise in multimodal preprocessing, vision towers and rotary position parity then you can procure our services
// by sending an email to info@swedishembedded.com.

//! The Qwen4 vision path on REAL released weights against the official Transformers implementation in fp32
//! (`tools/goldens/qwen4exp_dump_vision.py`): one picture and one seven-frame clip (the deterministic PNGs under
//! `tests/fixtures/vision`) through
//!
//!   * the processors' resize, normalization and patching (`ImageGeometry`), against the reference processor's patches;
//!   * the vision tower, every block's output and the merged rows, from the reference's own patches;
//!   * the chat encoding's single placeholders, their expansion (video timestamps and markers included) and the
//!     three-axis positions of every token, against the processor and `get_rope_index`;
//!   * the first four text layers of the real model (the slice of `real_slice.rs`) on the spliced embeddings at those
//!     positions: every layer's taps, the mixer read of every row and the logits of the last rows, once with the
//!     reference's own merged rows (the splice, the rotary rows and the text path alone) and once with the rows this
//!     crate's tower produced from the PNG files (the whole path).
//!
//! The vision weights come from `tools/goldens/qwen4exp_fetch_vision.py` (`testdata/qwen4exp/vision`), the text slice
//! from `qwen4exp_dump_real_slice.py` (`testdata/qwen4exp/slice4`) and the goldens are under
//! `testdata/golden/qwen4exp/vision`; with any absent the tests skip by name.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use brain_testutil::parity::Table;
use checkpoint::safetensors;
use qwen4exp::encoding::{open_tokenizer, parse_messages, render_tokens, EncodeOptions};
use qwen4exp::import::{open_dir, ImportScope};
use qwen4exp::trace::Trace;
use qwen4exp::vision::{self, expand_placeholders, rope_positions, rope_table, splice_rows, video_timestamps, VideoPlacement, VisionTower};
use qwen4exp::{Qwen4Config, Qwen4Model};

const DUMPER: &str = "tools/goldens/qwen4exp_dump_vision.py";
const FETCHER: &str = "tools/goldens/qwen4exp_fetch_vision.py";
const SLICER: &str = "tools/goldens/qwen4exp_dump_real_slice.py";
const GOLDEN: &str = "golden/qwen4exp/vision";
const RELEASE: &str = "qwen4exp/vision";
const SLICE: &str = "qwen4exp/slice4";
const FRAMES: usize = 7;
const FPS: f64 = 2.0;
const QUESTIONS: [(&str, &str, &str); 2] = [("image", "image", "What is shown in the picture?"), ("video", "video", "What happens in the clip?")];

/// The tower's blocks and merger: f32 on both sides, 27 residual blocks of width 1152 over at most 280 tokens. The
/// measured worst over every tap of both cases is far inside this (see the printed table).
const TOWER_REL_L2: f64 = 1e-4;
/// The text slice on the reference's own rows: the bound of `real_slice.rs` (f32 reduction order, four layers).
const TEXT_REL_L2: f64 = 1e-5;
/// The whole path, the rows from this crate's tower included.
const END_TO_END_REL_L2: f64 = 1e-4;

type Taps = HashMap<String, Vec<f32>>;

struct Fixture {
    cfg: Qwen4Config,
    golden: Taps,
    tower: VisionTower,
    release: PathBuf,
}

/// The tower, the goldens and the config, or why the tests skip.
fn fixture() -> Result<&'static Fixture, String> {
    static F: OnceLock<Result<Fixture, String>> = OnceLock::new();
    F.get_or_init(|| {
        let release = brain_testutil::testdata_path(RELEASE);
        if !release.join("model.safetensors").exists() || !release.join("config.json").exists() {
            return Err(format!("the vision weights {} are absent (run {FETCHER})", release.display()));
        }
        let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(release.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let dir = brain_testutil::testdata_path(GOLDEN);
        let source = brain_testutil::golden::Source::open(&dir, DUMPER).ok_or_else(|| format!("{} has no manifest (run {DUMPER})", dir.display()))?;
        let v = cfg.vision.as_ref().ok_or("the release has no vision config")?;
        let identity = [
            ("depth", v.depth),
            ("hidden_size", v.hidden_size),
            ("intermediate_size", v.intermediate_size),
            ("num_heads", v.num_heads),
            ("patch_size", v.patch_size),
            ("temporal_patch_size", v.temporal_patch_size),
            ("spatial_merge_size", v.spatial_merge_size),
            ("num_position_embeddings", v.num_position_embeddings),
            ("out_hidden_size", v.out_hidden_size),
        ]
        .map(|(name, x)| (name, x as i64));
        if !source.require(&identity) {
            return Err(format!("{} was dumped for another tower (re-run {DUMPER})", dir.display()));
        }
        let golden = read_taps(&dir.join("qwen4exp_vision.safetensors"));
        let tower = VisionTower::open(&release, &cfg, gpu_core::testgpu::dev(vision::pipelines()))?;
        Ok(Fixture { cfg, golden, tower, release })
    })
    .as_ref()
    .map_err(String::clone)
}

macro_rules! fixture_or_skip {
    () => {
        match fixture() {
            Ok(f) => f,
            Err(why) => {
                brain_testutil::skip(&why);
                return;
            }
        }
    };
}

fn read_taps(path: &Path) -> Taps {
    safetensors::read(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{}: {e}", path.display())).into_iter().map(|t| (t.name, t.data)).collect()
}

fn load_png(name: &str) -> imaging::pixels::Rgb8 {
    let bytes: &[u8] = match name {
        "image.png" => include_bytes!("../fixtures/vision/image.png"),
        "frame_0.png" => include_bytes!("../fixtures/vision/frame_0.png"),
        "frame_1.png" => include_bytes!("../fixtures/vision/frame_1.png"),
        "frame_2.png" => include_bytes!("../fixtures/vision/frame_2.png"),
        "frame_3.png" => include_bytes!("../fixtures/vision/frame_3.png"),
        "frame_4.png" => include_bytes!("../fixtures/vision/frame_4.png"),
        "frame_5.png" => include_bytes!("../fixtures/vision/frame_5.png"),
        "frame_6.png" => include_bytes!("../fixtures/vision/frame_6.png"),
        other => panic!("no fixture {other}"),
    };
    imaging::codec::decode(bytes).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn ids(t: &[f32]) -> Vec<u32> {
    t.iter().map(|&v| v as u32).collect()
}

fn grid(golden: &Taps, kind: &str) -> [u32; 3] {
    let g = &golden[&format!("{kind}/grid_thw")];
    [g[0] as u32, g[1] as u32, g[2] as u32]
}
/// The clip's placement: a clip of seven frames sampled at two frames per second takes the frame indices 0..7.
/// The clip's placement: the frame indices a clip of seven frames sampled at two frames per second takes are 0..7.
fn clip(f: &Fixture, golden_grid: [u32; 3]) -> VideoPlacement {
    let indices: Vec<u64> = (0..FRAMES as u64).collect();
    VideoPlacement { grid_thw: golden_grid, timestamps_s: video_timestamps(&indices, FPS, f.tower.spec().video.temporal_patch_size) }
}

#[brain_testutil::test]
fn the_tower_tensors_cover_the_manifest_in_both_directions() {
    let f = fixture_or_skip!();
    let reader = qwen4exp::import::open_vision_dir(&f.release, &f.cfg).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(reader.names().filter(|n| n.starts_with("model.visual.")).count(), 333);
}

#[brain_testutil::test]
fn the_processors_patches_equal_the_reference_processors() {
    let f = fixture_or_skip!();
    let spec = f.tower.spec();
    let mut table = Table::new(0.99999, 1e-3);

    let image = load_png("image.png");
    let p = spec.image.patches(&image);
    let want_grid = grid(&f.golden, "image");
    assert_eq!([1, p.h_bar / 16, p.w_bar / 16], want_grid, "image grid");
    table.check("image pixels", &p.pixels, &f.golden["image/pixels"]);

    let frames: Vec<_> = (0..FRAMES).map(|i| load_png(&format!("frame_{i}.png"))).collect();
    let refs: Vec<_> = frames.iter().collect();
    let v = spec.video.video_patches(&refs);
    assert_eq!([v.grid_t, v.h_bar / 16, v.w_bar / 16], grid(&f.golden, "video"), "video grid");
    table.check("video pixels", &v.pixels, &f.golden["video/pixels"]);
    table.print();
    table.assert_clean();
}

#[brain_testutil::test]
fn the_tower_matches_the_reference_block_by_block() {
    let f = fixture_or_skip!();
    let depth = f.tower.spec().tower.depth;
    let taps: Vec<u32> = (0..depth).collect();
    let mut table = Table::new(0.99999, TOWER_REL_L2);
    for (kind, ..) in QUESTIONS {
        let g = grid(&f.golden, kind);
        let (rows, blocks) = f.tower.encode(g, &f.golden[&format!("{kind}/pixels")], &taps);
        for (i, got) in blocks.iter().enumerate() {
            table.check(&format!("{kind} blocks.{i}.out"), got, &f.golden[&format!("{kind}/blocks.{i}.out")]);
        }
        table.check(&format!("{kind} merger.out"), &rows, &f.golden[&format!("{kind}/merger.out")]);
    }
    table.print();
    table.assert_clean();
}

fn single_placeholder_ids(f: &Fixture, role: &str, question: &str) -> Vec<u32> {
    let tok = open_tokenizer(&f.release.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let json = format!(r#"[{{"role":"user","content":[{{"type":"{role}"}},{{"type":"text","text":"{question}"}}]}}]"#);
    let messages = parse_messages(&json).unwrap_or_else(|e| panic!("{e}"));
    render_tokens(&tok, &messages, &[], &EncodeOptions { add_generation_prompt: true, ..EncodeOptions::default() }).unwrap_or_else(|e| panic!("{e}"))
}

#[brain_testutil::test]
fn placeholders_expand_and_positions_follow_the_processor_and_get_rope_index() {
    let f = fixture_or_skip!();
    let spec = f.tower.spec();
    let tok = open_tokenizer(&f.release.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    for (kind, role, question) in QUESTIONS {
        let single = single_placeholder_ids(f, role, question);
        assert_eq!(single, ids(&f.golden[&format!("{kind}/ids_single")]), "{kind}: the chat encoding's ids");

        let g = grid(&f.golden, kind);
        let (images, videos) = if kind == "image" { (vec![g], vec![]) } else { (vec![], vec![clip(f, g)]) };
        let expanded = expand_placeholders(&tok, &spec.tokens, spec, &single, &images, &videos).unwrap_or_else(|e| panic!("{kind}: {e}"));
        let want = ids(&f.golden[&format!("{kind}/ids")]);
        assert_eq!(expanded, want, "{kind}: expanded ids");

        let video_grids: Vec<[u32; 3]> = videos.iter().map(|v| v.grid_thw).collect();
        let positions = rope_positions(&spec.tokens, spec.tower.spatial_merge_size, &expanded, &images, &video_grids).unwrap_or_else(|e| panic!("{kind}: {e}"));
        let golden = &f.golden[&format!("{kind}/position_ids")];
        let rows = want.len();
        assert_eq!(golden.len(), 3 * rows);
        for (r, p) in positions.iter().enumerate() {
            let want = [golden[r] as u32, golden[rows + r] as u32, golden[2 * rows + r] as u32];
            assert_eq!(*p, want, "{kind}: position of token {r}");
        }
    }
}

#[brain_testutil::test]
fn a_placeholder_count_that_disagrees_with_the_visuals_is_refused() {
    let f = fixture_or_skip!();
    let spec = f.tower.spec();
    let tok = open_tokenizer(&f.release.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let single = single_placeholder_ids(f, "image", "What is shown in the picture?");
    assert!(expand_placeholders(&tok, &spec.tokens, spec, &single, &[], &[]).is_err());
    assert!(expand_placeholders(&tok, &spec.tokens, spec, &single, &[[1, 4, 4], [1, 4, 4]], &[]).is_err());
    // A run of placeholders that is not one grid's rows has no positions.
    let expanded = expand_placeholders(&tok, &spec.tokens, spec, &single, &[[1, 4, 4]], &[]).unwrap();
    assert!(rope_positions(&spec.tokens, 2, &expanded, &[[1, 6, 6]], &[]).is_err());
}

fn text_pipelines() -> &'static [(&'static str, &'static str)] {
    static P: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    P.get_or_init(qwen4exp::model::pipelines)
}

/// One spliced prompt through the slice's four real layers, compared with the reference's taps: the stage table of
/// `real_slice.rs`, the mixer read of every row and the last rows of the logits. `rows` are the vision rows to splice.
fn compare_spliced(f: &Fixture, model: &Qwen4Model<qwen4exp::import::Qwen4Source>, kind: &str, rows: &[f32], label: &str, rel_l2: f64, exact_routing: bool) {
    let spec = f.tower.spec();
    let text = &model.text();
    let prompt = ids(&f.golden[&format!("{kind}/ids")]);
    let g = grid(&f.golden, kind);
    let (images, videos) = if kind == "image" { (vec![g], vec![]) } else { (vec![], vec![g]) };
    let positions = rope_positions(&spec.tokens, spec.tower.spatial_merge_size, &prompt, &images, &videos).unwrap_or_else(|e| panic!("{e}"));
    let rope = rope_table(text, &positions).unwrap_or_else(|e| panic!("{e}"));
    let placeholder = if kind == "image" { spec.tokens.image } else { spec.tokens.video };

    let mut embedded = model.embed(&prompt).unwrap_or_else(|e| panic!("{e}"));
    splice_rows(&mut embedded, text.hidden_size, &prompt, &[(placeholder, rows)]).unwrap_or_else(|e| panic!("{e}"));
    let mut trace = Trace::on();
    let logits = model.forward_embedded(&mut model.fresh_state(), &prompt, embedded, Some(&rope), &mut trace).unwrap_or_else(|e| panic!("{e}"));

    let prefix = format!("{kind}/spliced/");
    let mut table = Table::new(0.99999, rel_l2);
    for (key, want) in f.golden.iter().filter(|(k, _)| k.starts_with(&prefix)).collect::<BTreeMap<_, _>>() {
        let stage = &key[prefix.len()..];
        if stage.ends_with(".lo") {
            continue;
        }
        if let Some(stage) = stage.strip_suffix(".hi") {
            // Hashed row ids reach 1.6e8, past f32's exact integers: `.hi` is v >> 24 and `.lo` is v & 0xffffff.
            let lo = &f.golden[&format!("{prefix}{stage}.lo")];
            let want: Vec<f32> = want.iter().zip(lo).map(|(&hi, &lo)| ((hi as u64) << 24 | lo as u64) as f32).collect();
            assert_eq!(trace.get(stage).unwrap_or_else(|| panic!("{label}: no {stage}")), &want[..], "{label} {stage}");
            continue;
        }
        if stage == "logits" {
            let vocab = text.vocab_size;
            let tail = &logits[logits.len() - want.len()..];
            assert_eq!(tail.len(), want.len());
            assert!(logits.len() >= vocab);
            table.check("logits (last rows)", tail, want);
            continue;
        }
        let got = trace.get(stage).unwrap_or_else(|| panic!("{label}: the forward records no {stage}"));
        if stage == "tokens" || (exact_routing && stage.ends_with("mlp.gate.indices")) {
            assert_eq!(got, &want[..], "{label} {stage}");
        } else if !stage.ends_with("mlp.gate.indices") {
            table.check(stage, got, want);
        }
    }
    println!("{label}");
    table.print();
    table.assert_clean();
}

#[brain_testutil::test]
fn spliced_prompts_match_the_reference_on_the_real_text_slice() {
    let f = fixture_or_skip!();
    let slice = brain_testutil::testdata_path(SLICE);
    if !slice.join("config.json").exists() || !slice.join("model.safetensors.index.json").exists() {
        brain_testutil::skip(&format!("the real-weight slice {} is absent (run {SLICER})", slice.display()));
        return;
    }
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(slice.join("config.json")).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let release = open_dir(&slice, &cfg, ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
    let model = Qwen4Model::from_release(gpu_core::testgpu::dev(text_pipelines()), &cfg, release).unwrap_or_else(|e| panic!("{e}"));

    let image = load_png("image.png");
    let frames: Vec<_> = (0..FRAMES).map(|i| load_png(&format!("frame_{i}.png"))).collect();
    let frame_refs: Vec<_> = frames.iter().collect();
    for (kind, ..) in QUESTIONS {
        // The reference's own rows: the splice, the rotary rows and the text layers alone.
        compare_spliced(f, &model, kind, &f.golden[&format!("{kind}/merger.out")], &format!("qwen4exp {kind} spliced, reference rows"), TEXT_REL_L2, true);
        // This crate's rows, from the PNG files through the processors and the tower: the whole path.
        let ours = if kind == "image" { f.tower.encode_image(&image) } else { f.tower.encode_video(&frame_refs) };
        assert_eq!(ours.grid_thw, grid(&f.golden, kind), "{kind}: grid");
        let mut rows = Table::new(0.9999, END_TO_END_REL_L2);
        rows.check(&format!("{kind} merged rows from the PNG files"), &ours.rows, &f.golden[&format!("{kind}/merger.out")]);
        rows.print();
        rows.assert_clean();
        compare_spliced(f, &model, kind, &ours.rows, &format!("qwen4exp {kind} spliced, this crate's rows"), END_TO_END_REL_L2, false);
    }
}
