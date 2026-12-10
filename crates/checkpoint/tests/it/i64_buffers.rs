// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! An `I64` tensor (a hash multiplier, a table offset) is read back bit-exact, where the float readers would round
//! it through `f32`; a tensor of another dtype and an unknown name are `None`. The raw bytes of a tensor can be
//! borrowed by range.

use checkpoint::weightio::WeightReader;

/// Larger than 2^24, so an `f32` round trip changes it.
const LARGE: i64 = 23_703_573_157_769;

#[test]
fn an_i64_tensor_is_read_exactly_and_raw_ranges_are_borrowed() {
    let dir = std::env::temp_dir().join(format!("brain-i64-buffers-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ints = [LARGE, -1, 0];
    let blob: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).chain(1.5f32.to_le_bytes()).collect();
    let header = serde_json::json!({
        "ints": {"dtype": "I64", "shape": [3], "data_offsets": [0, 24]},
        "float": {"dtype": "F32", "shape": [1], "data_offsets": [24, 28]},
    });
    let mut h = serde_json::to_vec(&header).unwrap();
    h.resize(h.len().next_multiple_of(8), b' ');
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&h);
    file.extend_from_slice(&blob);
    let path = dir.join("model.safetensors");
    std::fs::write(&path, file).unwrap();

    let r = WeightReader::open_hf_dir(&dir).unwrap();
    assert_eq!(r.tensor_i64("ints"), Some(ints.to_vec()));
    assert_ne!(r.tensor("ints").unwrap()[0] as i64, LARGE, "the float read of an I64 rounds, which is why the exact read exists");
    assert_eq!(r.tensor_i64("float"), None);
    assert_eq!(r.tensor_i64("absent"), None);

    // The raw bytes of a tensor are borrowed as stored, from any offset, and a range outside it is refused.
    assert_eq!(r.raw_range("ints", 8..16), Some(&(-1i64).to_le_bytes()[..]));
    assert_eq!(r.raw_range("float", 0..4), Some(&1.5f32.to_le_bytes()[..]));
    assert_eq!(r.raw_range("float", 0..5), None);
    assert_eq!(r.raw_range("absent", 0..1), None);
    std::fs::remove_dir_all(&dir).ok();
}
