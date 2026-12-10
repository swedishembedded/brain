// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The importer on a tiny release written with the real tensor naming: every tensor is served in the encoding it is
//! stored in, fused tensors are cut in place, and a checkpoint that is not the configured release is refused by name.

use checkpoint::packed::{Element, FloatFormat, QuantEncoding};
use checkpoint::safetensors::e4m3fn_to_f32;
use qwen4exp::import::{open_dir, ImportError, ImportScope, Qwen4Source};
use qwen4exp::manifest::{Layout, StoredDtype, StoredTensor, Trainability};

use crate::manifest::{parse, real_config, BF16_TENSORS, FP8_BLOCK, FP8_TENSORS};
use crate::ple::stored as stored_buffer;
use crate::support::{code, scale, tiny_config, value, write_header_only, Release, TempDir, TINY_FP8_BLOCK};

const ALL: ImportScope = ImportScope { mtp: true, vision: true };
const FP8: Layout = Layout::Fp8 { block: TINY_FP8_BLOCK };

fn open(release: &Release, scope: ImportScope) -> (TempDir, Result<Qwen4Source, ImportError>) {
    let dir = TempDir::new("import");
    release.write(dir.path());
    let src = open_dir(dir.path(), &tiny_config(), scope);
    (dir, src)
}

fn read(src: &Qwen4Source, name: &str) -> Vec<f32> {
    let n = src.packed().descriptor(name).unwrap_or_else(|| panic!("{name} is not served")).numel();
    src.packed().read_range(name, 0, n).unwrap().unwrap()
}

/// Stored values of the BF16 tensor `name`, elements `range`.
fn stored(name: &str, range: std::ops::Range<u64>) -> Vec<f32> {
    range.map(|i| value(name, i)).collect()
}

#[brain_testutil::test]
fn a_bf16_release_is_served_under_canonical_names_in_its_stored_encoding() {
    let (_dir, src) = open(&Release::new(Layout::Bf16), ALL);
    let src = src.unwrap_or_else(|e| panic!("{e}"));

    let tok = "model.language_model.embed_tokens.weight";
    assert_eq!(read(&src, "tok.weight"), stored(tok, 0..64 * 32));
    assert_eq!(src.packed().descriptor("tok.weight").unwrap().encoding, QuantEncoding::bf16(), "no fp32 copy: the stored dtype is the served one");

    // A zero-centred gain is stored as `w` and served as `1 + w`; the gated DeltaNet norm is plain.
    let hc = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight";
    assert_eq!(read(&src, "blocks.0.attn_hyper_connection.hc_norm.weight"), stored(hc, 0..64).iter().map(|v| v + 1.0).collect::<Vec<_>>());
    let gdn = "model.language_model.layers.0.linear_attn.norm.weight";
    assert_eq!(read(&src, "blocks.0.linear_attn.norm.weight"), stored(gdn, 0..4));

    // Experts: the fused gate_up is cut per expert (gate rows, then up rows), down per expert.
    let (ff, d) = (16u64, 32u64);
    let gate_up = "model.language_model.layers.2.mlp.experts.gate_up_proj";
    let up_of_expert_3 = 3 * 2 * ff * d + ff * d;
    assert_eq!(read(&src, "blocks.2.mlp.experts.3.up.weight"), stored(gate_up, up_of_expert_3..up_of_expert_3 + ff * d));
    assert_eq!(read(&src, "blocks.2.mlp.experts.0.gate.weight"), stored(gate_up, 0..ff * d));
    let down = "model.language_model.layers.2.mlp.experts.down_proj";
    assert_eq!(read(&src, "blocks.2.mlp.experts.1.down.weight"), stored(down, d * ff..2 * d * ff));

    // The indexer's fused projection: 2 query heads of 4, then the key head.
    let qk = "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight";
    assert_eq!(read(&src, "blocks.3.self_attn.indexer.q_proj.weight"), stored(qk, 0..8 * d));
    assert_eq!(read(&src, "blocks.3.self_attn.indexer.k_proj.weight"), stored(qk, 8 * d..12 * d));
    let q = "model.language_model.layers.3.self_attn.q_proj.weight";
    assert_eq!(read(&src, "blocks.3.self_attn.q_proj.weight"), stored(q, 0..2 * 8 * 2 * d), "the gated query projection keeps its interleaved layout");
}

#[brain_testutil::test]
fn the_mtp_head_and_vision_tower_are_served_only_when_asked_for() {
    let release = Release::new(Layout::Bf16);
    let (_d, text_only) = open(&release, ImportScope::default());
    let text_only = text_only.unwrap_or_else(|e| panic!("{e}"));
    assert!(text_only.packed().descriptor("mtp.fc_hidden.weight").is_none());
    assert!(text_only.packed().descriptor("visual.merger.norm.weight").is_none());
    assert!(text_only.packed().descriptor("blocks.0.linear_attn.A_log").is_some());

    let (_d, full) = open(&release, ALL);
    let full = full.unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(read(&full, "mtp.fc_hidden.weight"), stored("mtp.fc_hidden.weight", 0..32 * 32));
    assert!(full.packed().descriptor("mtp.blocks.0.mlp.experts.3.down.weight").is_some());
    assert!(full.packed().descriptor("visual.blocks.1.attn.qkv.weight").is_some());
}

#[brain_testutil::test]
fn an_fp8_release_keeps_its_codes_and_applies_its_scale_grid_and_table_scale() {
    let (_dir, src) = open(&Release::new(FP8), ImportScope::default());
    let src = src.unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(src.manifest().layout(), FP8, "the layout is read from the checkpoint");

    let name = "blocks.1.mlp.experts.2.gate.weight";
    let enc = &src.packed().descriptor(name).unwrap().encoding;
    assert_eq!(enc.element, Element::Float(FloatFormat::E4M3Fn));
    assert_eq!(enc.scales.len(), 1, "scales stay with the payload");

    // gate [16, 32] in 16x16 tiles: a [1, 2] grid.
    let payload = "model.language_model.layers.1.mlp.experts.2.gate_proj.weight";
    let grid = format!("{payload}_scale_inv");
    let got = read(&src, name);
    for (row, col) in [(0u64, 0u64), (5, 17), (15, 31)] {
        let i = row * 32 + col;
        let want = e4m3fn_to_f32(code(payload, i)) * scale(&grid, col / 16);
        assert_eq!(got[i as usize], want, "element ({row}, {col})");
    }

    // The table's one scale applies to every shard; rows keep their global order across shards.
    let shard_rows = 120u64;
    let shard = |s: u64| format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
    let rows = src.ple_rows(1, &[shard_rows + 3, 7]).unwrap();
    let want = |s: u64, row: u64| (0..4).map(|c| e4m3fn_to_f32(code(&shard(s), row * 4 + c)) * 0.5).collect::<Vec<_>>();
    assert_eq!(rows, [want(1, 3), want(0, 7)].concat());
}

#[brain_testutil::test]
fn ple_rows_read_a_bf16_table_without_assembling_it() {
    let (_dir, src) = open(&Release::new(Layout::Bf16), ImportScope::default());
    let src = src.unwrap_or_else(|e| panic!("{e}"));
    // The second PLE layer (decoder layer 3) has 156 rows per shard, so its second shard starts at row 156.
    let shard = "model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_1.weight";
    assert_eq!(src.ple_rows(3, &[156 + 10]).unwrap(), stored(shard, 40..44));
    assert!(src.ple_rows(3, &[312]).is_err(), "a row past the table is refused");
    assert!(src.ple_rows(0, &[0]).is_err(), "a layer without a table is refused");
}

#[brain_testutil::test]
fn a_tensor_the_checkpoint_lacks_is_refused_by_name() {
    for layout in [Layout::Bf16, FP8] {
        let mut release = Release::new(layout);
        let victim = "model.language_model.layers.1.linear_attn.in_proj_qkv.weight";
        release.remove(victim);
        let (_d, src) = open(&release, ImportScope::default());
        match src {
            Err(ImportError::Coverage { missing, unexpected, mismatched }) => {
                assert_eq!((missing, unexpected.len(), mismatched.len()), (vec![victim.to_string()], 0, 0));
            }
            other => panic!("{layout:?}: expected a coverage error, got {:?}", other.err()),
        }
    }
}

#[brain_testutil::test]
fn a_tensor_the_manifest_does_not_know_is_refused_by_name_unless_policy_skips_it() {
    let mut release = Release::new(Layout::Bf16);
    let (mut stray, bytes) = release.find("model.language_model.layers.0.linear_attn.A_log").clone();
    stray.name = "model.language_model.layers.0.linear_attn.bogus.weight".into();
    release.tensors.push((stray.clone(), bytes.clone()));
    let (_d, src) = open(&release, ImportScope::default());
    match src {
        Err(ImportError::Coverage { unexpected, .. }) => assert_eq!(unexpected, [stray.name.clone()]),
        other => panic!("expected a coverage error, got {:?}", other.err()),
    }

    // An unknown tensor under the MTP prefix is skipped when the head is not imported, and refused when it is.
    release.tensors.pop();
    stray.name = "mtp.layers.0.unmodelled.weight".into();
    release.tensors.push((stray.clone(), bytes));
    assert!(open(&release, ImportScope::default()).1.is_ok());
    match open(&release, ImportScope { mtp: true, vision: false }).1 {
        Err(ImportError::Coverage { unexpected, .. }) => assert_eq!(unexpected, [stray.name]),
        other => panic!("expected a coverage error, got {:?}", other.err()),
    }
}

#[brain_testutil::test]
fn a_missing_mtp_tensor_matters_only_when_the_head_is_imported() {
    let mut release = Release::new(Layout::Bf16);
    let victim = "mtp.layers.0.mlp.shared_expert_gate.weight";
    release.remove(victim);
    assert!(open(&release, ImportScope::default()).1.is_ok());
    match open(&release, ImportScope { mtp: true, vision: false }).1 {
        Err(ImportError::Coverage { missing, .. }) => assert_eq!(missing, [victim]),
        other => panic!("expected a coverage error, got {:?}", other.err()),
    }
}

#[brain_testutil::test]
fn a_tensor_of_the_wrong_shape_or_dtype_is_refused_by_name() {
    let mut release = Release::new(Layout::Bf16);
    let name = "model.language_model.layers.0.mlp.gate.weight";
    let at = release.tensors.iter().position(|(t, _)| t.name == name).unwrap();
    release.tensors[at].0.shape = vec![32, 4];
    let wrong_dtype = "model.language_model.layers.0.linear_attn.A_log";
    let at2 = release.tensors.iter().position(|(t, _)| t.name == wrong_dtype).unwrap();
    release.tensors[at2].0.dtype = StoredDtype::F32;
    release.tensors[at2].1 = vec![0; 16];
    match open(&release, ImportScope::default()).1 {
        Err(ImportError::Coverage { mismatched, .. }) => {
            assert_eq!(mismatched.len(), 2, "{mismatched:?}");
            assert!(mismatched.iter().any(|m| m.starts_with(name)) && mismatched.iter().any(|m| m.starts_with(wrong_dtype)));
        }
        other => panic!("expected a coverage error, got {:?}", other.err()),
    }
}

#[brain_testutil::test]
fn the_integer_buffers_are_derived_and_a_stored_copy_must_agree() {
    let release = Release::new(Layout::Bf16);
    let (_d, src) = open(&release, ImportScope::default());
    let src = src.unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(src.buffer("blocks.1.ple.ngram_heads_vocab_sizes"), Some(&[53, 59, 61, 67][..]));
    assert_eq!(src.buffer("blocks.3.ple.ngram_heads_offsets").map(<[i64]>::len), Some(4));

    // A release that does not store them is served the derived values.
    let mut without = Release::new(Layout::Bf16);
    without.tensors.retain(|(t, _)| t.dtype != StoredDtype::I64);
    let (_d, src) = open(&without, ImportScope::default());
    assert_eq!(src.unwrap().buffer("blocks.1.ple.ngram_heads_vocab_sizes"), Some(&[53, 59, 61, 67][..]));

    // One that stores a different value is refused.
    let mut wrong = Release::new(Layout::Bf16);
    let name = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes";
    let at = wrong.tensors.iter().position(|(t, _)| t.name == name).unwrap();
    wrong.tensors[at].1 = [53i64, 59, 61, 71].iter().flat_map(|v| v.to_le_bytes()).collect();
    match open(&wrong, ImportScope::default()).1 {
        Err(ImportError::BufferMismatch { name: n, stored, derived }) => {
            assert_eq!((n.as_str(), stored, derived), (name, vec![53, 59, 61, 71], vec![53, 59, 61, 67]));
        }
        other => panic!("expected a buffer mismatch, got {:?}", other.err()),
    }
}

/// The headers of a real release (no data) as a checkpoint: a sparse file of the release's size, with the real I64
/// buffers written in.
fn open_real_headers(fixture: &str) -> (TempDir, Qwen4Source) {
    let tensors: Vec<StoredTensor> = parse(fixture)
        .into_iter()
        .map(|(name, (dtype, shape))| StoredTensor { name, dtype: StoredDtype::from_safetensors(&dtype).unwrap(), shape, required: true })
        .collect();
    let dir = TempDir::new("real");
    write_header_only(dir.path(), &tensors, |name| stored_buffer(name.rsplit('.').next().unwrap()));
    let src = open_dir(dir.path(), &real_config(), ALL).unwrap_or_else(|e| panic!("{e}"));
    (dir, src)
}

#[brain_testutil::test]
fn the_real_bf16_release_headers_open_with_every_tensor_accounted_for() {
    let (_dir, src) = open_real_headers(BF16_TENSORS);
    assert_eq!(src.manifest().layout(), Layout::Bf16);
    let served = src.packed().names().len();
    // The integer buffers are derived and the table shards are row-addressed: neither is a packed tensor.
    let unpacked = src.manifest().entries().iter().filter(|e| matches!(e.trainability, Trainability::Buffer | Trainability::Table)).count();
    assert_eq!(served + unpacked, src.manifest().entries().len());
    assert_eq!(src.packed().descriptor("blocks.39.mlp.experts.255.down.weight").unwrap().shape, [2048, 512]);
    assert_eq!(src.buffer("blocks.1.ple.layer_multipliers"), Some(&stored_buffer("layer_multipliers")[..]));
    // The 160M-row table is addressed by row: the last row of the last shard is read, nothing else.
    let rows = 128 * 1_250_028u64;
    assert_eq!(src.ple_rows(1, &[rows - 1]).unwrap().len(), 128);
}

#[brain_testutil::test]
fn the_real_fp8_release_headers_open_with_every_tensor_accounted_for() {
    let (_dir, src) = open_real_headers(FP8_TENSORS);
    assert_eq!(src.manifest().layout(), Layout::Fp8 { block: FP8_BLOCK });
    let expert = src.packed().descriptor("blocks.39.mlp.experts.255.down.weight").unwrap();
    assert_eq!(expert.encoding.element, Element::Float(FloatFormat::E4M3Fn));
    assert_eq!(expert.shape, [2048, 512]);
    assert_eq!(src.ple_rows(1, &[128 * 1_250_028 - 1]).unwrap().len(), 128);
}
