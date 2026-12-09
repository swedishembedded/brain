// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The smallest Qwen3-TTS checkpoint in the model store that clones a voice,
//! for the tests that need real weights. `None` (the test then skips) when it
//! holds none.

use qwen3tts::TtsPaths;

/// The smallest Qwen3-TTS checkpoint in the model store that clones a voice (its
/// speaker encoder included): what the real-weight tests speak, clone and train
/// with. Skips (and says so) when it holds none. A store also holds checkpoints
/// without one (a CustomVoice model, a local smoke export), which are smaller.
pub fn store_paths() -> Option<TtsPaths> {
    let found = brain_modelstore::default_root().and_then(|root| qwen3tts::spec::store_checkpoints(&root).into_iter().find(|p| p.require(true).is_ok()));
    if found.is_none() {
        brain_testutil::skip("no Qwen3-TTS checkpoint in the model store");
    }
    found
}

/// The resident engine on the device the binary's `--device` names, its batched decoder as wide as the card's free
/// memory holds (the served engine's own re-plan, `engine::device_streams_within`, over the same estimate: the f32
/// weights with a third on top, plus the decoder's KV pool). Without a card the decoder is the default width.
pub fn device_engine(paths: &TtsPaths) -> qwen3tts::ResidentEngine {
    let free = brain_testutil::device::cards().first().and_then(|&card| brain_testutil::device::driver_free_mib(card)).map(|mib| mib << 20);
    let streams = match free {
        Some(bytes) => {
            let weights = paths.f32_weight_bytes();
            let cost = |n| weights + weights / 3 + qwen3tts::batched::kv_pool_bytes(paths, n).unwrap_or(0);
            qwen3tts::engine::device_streams_within(bytes, cost).expect("not even a one-stream decoder fits the card")
        }
        None => qwen3tts::engine::DEVICE_STREAMS,
    };
    qwen3tts::ResidentEngine::load_streams(paths, qwen3tts::engine::Placement::Device, streams).unwrap()
}
