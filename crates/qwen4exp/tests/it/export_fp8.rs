// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for delivering fine-tuned and edited checkpoints in the format their
// release ships in, for its clients. If your team needs expertise in checkpoint formats and model delivery then you
// can procure our services by sending an email to info@swedishembedded.com.

//! Exporting from an FP8 release: the tiny FP8 release (the importer tests' fixture) written back as a BF16 release.
//! Every tensor the FP8 release stores otherwise than the BF16 layout has it is decoded and written BF16; the export
//! opens as a BF16 base and holds what the FP8 release held, to the BF16 rounding of each value.

use model::finetune::ChatTrainer;
use qwen4exp::import::{open_dir, ImportScope};
use qwen4exp::manifest::{Layout, StoredDtype};
use qwen4exp::train::export::CONVERTED_PREFIX;
use qwen4exp::train::finetune::Qwen4Trainer;
use qwen4exp::weights::Weights;

use super::support::{tiny_config, tiny_config_json, Release, TempDir, TINY_FP8_BLOCK};

/// The tiny FP8 release in `dir`: its tensors and a `config.json` that declares the FP8 grid.
fn fp8_release(dir: &std::path::Path) {
    Release::new(Layout::Fp8 { block: TINY_FP8_BLOCK }).write(dir);
    let mut config = tiny_config_json();
    config["quantization_config"] = serde_json::json!({"quant_method": "fp8", "weight_block_size": [TINY_FP8_BLOCK, TINY_FP8_BLOCK]});
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
}

#[brain_testutil::test]
fn an_fp8_release_is_exported_as_a_bf16_release_that_holds_what_it_held() {
    let dir = TempDir::new("export-fp8");
    let (base, out) = (dir.0.join("base"), dir.0.join("out"));
    std::fs::create_dir_all(&base).unwrap();
    fp8_release(&base);
    Qwen4Trainer::export_checkpoint(&base, &base, &out, None, &mut || true).unwrap_or_else(|e| panic!("{e}"));

    let cfg = tiny_config();
    let scope = ImportScope { mtp: true, vision: false };
    let was = open_dir(&base, &cfg, scope).unwrap_or_else(|e| panic!("{e}"));
    let now = open_dir(&out, &cfg, scope).unwrap_or_else(|e| panic!("the export opens as a release: {e}"));
    assert_eq!(was.manifest().layout(), Layout::Fp8 { block: TINY_FP8_BLOCK });
    assert_eq!(now.manifest().layout(), Layout::Bf16, "the export is a BF16 release");
    let mut tables = 0;
    for e in was.manifest().entries().iter().filter(|e| e.trainability != qwen4exp::manifest::Trainability::Buffer && e.site != qwen4exp::manifest::Site::Vision) {
        // a table is read by row, below
        if e.canonical.contains(".ngram_embedding.shard_") {
            tables += 1;
            continue;
        }
        let (a, b) = (was.tensor(&e.canonical).unwrap(), now.tensor(&e.canonical).unwrap());
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs() / (x.abs() + 1e-3)).fold(0.0f32, f32::max);
        assert!(worst < 1.0 / 128.0, "{}: the BF16 export differs from the FP8 release by {worst:.2e}", e.canonical);
    }
    assert!(tables > 0, "the release holds FP8 tables");
    // the FP8 tables are rows of the same values, read by row
    let rows: Vec<u64> = vec![0, 3, 7];
    let (a, b) = (was.ple_rows(1, &rows).unwrap(), now.ple_rows(1, &rows).unwrap());
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= x.abs() / 128.0 + 1e-6), "the table rows survive the conversion to BF16");

    let released: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out.join("config.json")).unwrap()).unwrap();
    assert!(released.get("quantization_config").is_none(), "a BF16 release does not declare an FP8 grid");
    let converted = std::fs::read_dir(&out).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().starts_with(CONVERTED_PREFIX)).count();
    assert!(converted > 0, "the tensors the FP8 release stores otherwise are written decoded");
    let dtypes: Vec<StoredDtype> = now.manifest().stored().iter().map(|t| t.dtype).collect();
    assert!(!dtypes.contains(&StoredDtype::F8E4M3), "the BF16 layout holds no FP8 tensor");
}

#[brain_testutil::test]
fn a_stopped_fp8_export_leaves_nothing_behind() {
    let dir = TempDir::new("export-fp8-stop");
    let (base, out) = (dir.0.join("base"), dir.0.join("out"));
    std::fs::create_dir_all(&base).unwrap();
    fp8_release(&base);
    let mut asked = 0;
    let err = Qwen4Trainer::export_checkpoint(&base, &base, &out, None, &mut || {
        asked += 1;
        asked < 4
    })
    .expect_err("stopped");
    assert!(err.to_string().contains("cancel"), "{err}");
    assert!(!out.exists(), "nothing the export wrote is left behind");
}
