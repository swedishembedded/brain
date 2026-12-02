// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The manifest the release's config implies: its totals equal the index's, its parameter groups equal the counts
//! derived from the reference, and each storage encoding describes the stored layout.

use checkpoint::packed::{Element, FloatFormat, ScaleGranularity};
use deepseek41::{Deepseek41Config, Manifest, Role, Site, StoredDtype};

use crate::fixture::{header_u64, CONFIG};

fn manifest() -> Manifest {
    Manifest::from_config(&Deepseek41Config::from_json(CONFIG).unwrap()).unwrap_or_else(|e| panic!("{e}"))
}

fn params_where(m: &Manifest, keep: impl Fn(Role, Site) -> bool) -> u64 {
    m.params().iter().filter(|p| keep(p.role, p.site)).map(|p| p.numel()).sum()
}

#[brain_testutil::test]
fn the_manifest_stores_the_bytes_and_tensors_the_index_declares() {
    let m = manifest();
    assert_eq!(m.names().len() as u64, header_u64("tensors"));
    assert_eq!(m.total_bytes(), header_u64("total_size"));
    assert_eq!(m.total_bytes(), 510_286_023_000);
}

#[brain_testutil::test]
fn parameter_groups_match_the_counts_derived_from_the_reference() {
    let m = manifest();
    // fp4 counted unpacked, scales excluded: what both releases' cards publish.
    assert_eq!(m.logical_params(), 763_205_315_794);
    let backbone = |r: Role, s: Site| matches!(s, Site::Layer(_) | Site::Global) && r != Role::Engram;
    assert_eq!(params_where(&m, backbone), 551_566_180_464);
    assert_eq!(params_where(&m, |r, s| r == Role::RoutedExpert && matches!(s, Site::Layer(_))), 543_581_798_400);
    let tables: u64 = m.params().iter().filter(|p| p.role == Role::Engram && p.descriptor.name.ends_with("engram.embed.weight")).map(|p| p.numel()).sum();
    assert_eq!(tables, 196_613_849_600);
    assert_eq!(params_where(&m, |r, _| r == Role::Engram) - tables, 314_654_720);
    assert_eq!(params_where(&m, |_, s| matches!(s, Site::Stage(_))), 14_225_362_530);
    assert_eq!(params_where(&m, |_, s| s == Site::Vision), 485_268_480);
    let scales: u64 = m.params().iter().filter_map(|p| p.scale.as_ref()).map(|s| s.numel()).sum();
    assert_eq!(scales, 23_563_015_184);
    // Every routed expert of every layer and stage is there once per projection.
    let experts = m.params().iter().filter(|p| p.role == Role::RoutedExpert).count();
    assert_eq!(experts, 3 * (40 * 384 + 3 * 128));
}

#[brain_testutil::test]
fn each_encoding_describes_its_stored_layout() {
    let m = manifest();

    // fp8 with 32x32 UE8M0 tiles; edge tiles round up.
    let (p, t) = m.get("layers.0.attn.wq_a.weight").unwrap();
    assert_eq!((t.dtype, t.shape.as_slice()), (StoredDtype::F8E4M3, &[1280u64, 5120][..]));
    let s = p.scale.as_ref().unwrap();
    assert_eq!((s.name.as_str(), s.dtype, s.shape.as_slice()), ("layers.0.attn.wq_a.scale", StoredDtype::F8E8M0, &[40u64, 160][..]));
    assert_eq!(p.descriptor.encoding.element, Element::Float(FloatFormat::E4M3Fn));
    assert_eq!((p.descriptor.encoding.scales[0].granularity, p.descriptor.encoding.scales[0].format), (ScaleGranularity::Tile2d { rows: 32, cols: 32 }, FloatFormat::E8M0));
    assert_eq!((p.role, p.site), (Role::Attention, Site::Layer(0)));
    let (_, s) = m.get("layers.3.ffn.shared_experts.w2.scale").unwrap();
    assert_eq!(s.shape, [160, 72]);

    // fp4 experts: two codes a byte, one UE8M0 per 32 along a row; the logical shape is the unpacked one.
    let (p, t) = m.get("mtp.1.ffn.experts.127.w2.weight").unwrap();
    assert_eq!((t.dtype, t.shape.as_slice()), (StoredDtype::I8, &[5120u64, 1152][..]));
    assert_eq!(p.descriptor.shape, [5120, 2304]);
    assert_eq!(p.descriptor.encoding.element, Element::Float(FloatFormat::E2M1));
    assert_eq!(p.scale.as_ref().unwrap().shape, [5120, 72]);
    assert_eq!((p.role, p.site, p.expert), (Role::RoutedExpert, Site::Stage(1), Some(127)));
    assert!(m.get("mtp.1.ffn.experts.128.w2.weight").is_none(), "a DSpark stage has 128 experts");

    // Engram tables: fp8 rows, one UE8M0 per 32.
    let (p, t) = m.get("layers.14.engram.embed.weight").unwrap();
    assert_eq!((t.dtype, t.shape.as_slice()), (StoredDtype::F8E4M3, &[384_016_682u64, 256][..]));
    assert_eq!(p.descriptor.encoding.scales[0].granularity, ScaleGranularity::Block(32));
    assert_eq!(p.scale.as_ref().unwrap().shape, [384_016_682, 8]);
    assert_eq!(m.get("layers.1.engram.wkv.scale").unwrap().1.shape, [800, 192]);

    // Unscaled tensors.
    for (name, dtype, role) in [
        ("layers.2.attn.compressor.wgate.weight", StoredDtype::Bf16, Role::Compressor),
        ("layers.24.attn.indexer.weights_proj.weight", StoredDtype::Bf16, Role::Indexer),
        ("layers.39.hc_ffn_fn", StoredDtype::F32, Role::Hc),
        ("layers.5.ffn.gate.bias_vl", StoredDtype::F32, Role::Router),
        ("mtp.2.confidence_head.proj.weight", StoredDtype::Bf16, Role::Dspark),
        ("aligner.w1.weight", StoredDtype::Bf16, Role::Vision),
    ] {
        let (p, t) = m.get(name).unwrap_or_else(|| panic!("{name}"));
        assert_eq!((t.dtype, p.role, p.scale.is_none()), (dtype, role, true), "{name}");
    }

    // Roles follow the source layer lists: a ratio-1 KV source has no gate, a non-owning indexer no keys.
    for absent in ["layers.20.attn.compressor.wgate.weight", "layers.24.attn.indexer.wk.weight", "layers.3.attn.compressor.wkv.weight", "mtp.0.attn.indexer.wq_b.weight"] {
        assert!(m.get(absent).is_none(), "{absent}");
    }
}
