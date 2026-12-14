// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Deriving an API capability set from a model's `capability::Manifest`, and the
//! per-provider exposure filter.
//!
//! `api_caps` reads the *shape* of a model's actions — nothing is hard-coded per
//! model — so a new model shows up in the right `/models` list automatically:
//! - **Chat**: a streaming action **named `generate`** taking a `prompt`/`messages`/
//!   `text` param and emitting a `Text` output. Named, not just shaped, because the
//!   chat handlers always dispatch the literal action `"generate"`
//!   (`openai.rs`/`anthropic.rs`) — a differently-shaped-but-similar action (e.g.
//!   FastVLM's streaming `caption`, which also takes a `prompt` and emits `Text`)
//!   would be listed but then fail `ActionSpec::validate` on the chat params it
//!   doesn't declare.
//! - **Embeddings**: an action **named `embed`** that also takes a `text` param.
//!   Named AND shaped, for two independent reasons `/v1/embeddings`
//!   (`openai.rs::handle_embeddings`) breaks on otherwise-plausible matches: it
//!   always dispatches the literal action `"embed"` with a `text` param — never a
//!   blob — and always reads the result back from an `outputs.mean` scalar. That
//!   rules out two real models that used to slip through a looser "any embedding-
//!   shaped output" check: CLIP's `embed_text`/`embed_image` (right shape, wrong
//!   name — dispatch would 500 with "no action 'embed'") and FaceNet's `embed`
//!   (right name, but it takes a required `image` blob and no `text` param at all
//!   — dispatch would 400 on the missing input). LFM's `embed` (a `text` param,
//!   falling back to a `text` blob for long documents, and it actually populates
//!   `outputs.mean`) is the shape this rule is built to admit.
//! - **ImageGen**: a pure text-to-image action — see [`text2image_action`]. Not just
//!   "emits an `Image`", because `/images/generations` only ever dispatches that one
//!   action; image-*editing* models (restore/upscale/vqgan) emit `Image` too but have
//!   no such action and would otherwise be advertised on a route that answers 404 for them.
//!
//! - **Transcription**: an action **named `transcribe`** taking an `audio` blob and
//!   emitting `Text` - the shared speech-to-text contract
//!   (`audio::asr_caps::transcribe_spec`) that `/audio/transcriptions` dispatches.
//!
//! - **Video**: a sellable action declaring a `VideoContract` with no input clip
//!   (`capability::video`), which `/videos` renders.
//!
//! OpenAI/OpenRouter expose Chat ∪ Embeddings ∪ ImageGen ∪ Transcription ∪ Speech ∪
//! Video (any capability in [`CapSet::any`]); Anthropic exposes Chat only.

use brain_arch::support::{serving_support, Support};
use capability::{Manifest, Media};
use residency::Executor;
use serde_json::Value;

use crate::surface::Provider;

/// The set of API capabilities a model advertises.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapSet {
    pub chat: bool,
    /// Chat whose `generate` action accepts `tools` (function calling).
    pub tools: bool,
    /// How many images a chat request may carry: the `generate` action's
    /// declared `image`, `image1`, ... inputs, counted while they run on
    /// unbroken. `0` is a model that reads no images.
    pub max_images: usize,
    /// Chat whose `generate` action reads an `audio` clip beside the prompt.
    pub audio_input: bool,
    pub embeddings: bool,
    pub image: bool,
    /// Speech to text, served on `/audio/transcriptions`.
    pub transcription: bool,
    /// Text to speech, served on `/audio/speech`: an action declaring a [`capability::speech::SpeechContract`] and
    /// returning an `audio` blob.
    pub speech: bool,
    /// Text to speech that imitates a recorded voice: one of its speech actions reads a reference recording.
    pub speech_reference: bool,
    /// Video generation offered as a product, served on `/videos`: a sellable
    /// action declaring a `capability::video::VideoContract` with no input clip.
    pub video: bool,
    /// Chat whose `generate` action constrains its answer to a `response_format` (a JSON object or a JSON schema) as
    /// it decodes: every answer parses and validates. A model without it refuses a non-text `response_format`.
    pub structured_output: bool,
    /// A document reader: the manifest's task tags carry
    /// [`capability::presentation::task::DOCUMENT_UNDERSTANDING`] (an OCR model, as against a general vision model).
    pub document_understanding: bool,
}

impl CapSet {
    /// Does this model advertise any exposable capability?
    pub fn any(&self) -> bool {
        self.chat || self.embeddings || self.image || self.transcription || self.speech || self.video
    }

    /// Chat that reads images beside the prompt.
    pub fn vision(&self) -> bool {
        self.max_images > 0
    }

    /// What a chat request to this model may carry, as model cards spell it.
    pub fn input_modalities(&self) -> Vec<&'static str> {
        let mut modalities = vec!["text"];
        if self.vision() {
            modalities.push("image");
        }
        if self.audio_input {
            modalities.push("audio");
        }
        modalities
    }

    /// The capability names a model card lists, in a fixed order.
    pub fn names(&self) -> Vec<&'static str> {
        [
            ("chat", self.chat),
            ("tools", self.tools),
            ("vision", self.vision()),
            ("embeddings", self.embeddings),
            ("images", self.image),
            ("transcription", self.transcription),
            ("speech", self.speech),
            ("video", self.video),
        ]
            .into_iter()
            .filter_map(|(name, on)| on.then_some(name))
            .collect()
    }
}

/// What a `/models` card is built from: one exposed model's manifest-derived facts.
/// A limit the manifest does not state is `None`, never a guessed number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: String,
    pub caps: CapSet,
    pub max_context_tokens: Option<u64>,
    /// The most new tokens one request may ask for: the `generate` action's declared
    /// `max_new` upper bound.
    pub max_output_tokens: Option<u64>,
    /// How far the serving of the model's architecture is certified
    /// (`brain_arch::support`): [`Support::Preview`] for a model whose
    /// manifest declares no architecture, never production by default.
    pub support: Support,
    /// The architecture of the weights it serves, as its manifest declares it (`None` when nobody declared one): what
    /// its per-capability certification is looked up by.
    pub architecture: Option<String>,
    /// The width of the vectors an embedding model returns, when its manifest states it.
    pub embedding_dim: Option<u64>,
    /// The request fields the model's `generate` action honours ([`crate::sampling::honoured`]): the sampling
    /// parameters a client may send it. Empty for a model without one.
    pub sampling_parameters: Vec<&'static str>,
    /// What each of the model's speech actions takes, in `/audio/speech`'s own terms
    /// ([`capability::speech::SpeechContract::listing`]), in manifest order. Empty for a model that does not speak.
    pub speech_modes: Vec<serde_json::Value>,
}

impl ModelInfo {
    fn of(m: &Manifest) -> ModelInfo {
        let generate = m.actions.iter().find(|a| a.name == "generate");
        let sampling_parameters = generate.map(|a| crate::sampling::honoured(|name| a.params.iter().any(|p| p.name == name))).unwrap_or_default();
        let max_output_tokens = generate
            .and_then(|a| a.params.iter().find(|p| p.name == crate::sampling::MAX_TOKENS_PARAM))
            .and_then(|p| p.max)
            .filter(|max| max.is_finite() && *max >= 1.0)
            .map(|max| max as u64);
        let support = m.architecture.as_deref().map_or(Support::Preview, serving_support);
        let speech_modes = speech_actions(m).filter_map(|a| a.speech.as_ref()).map(|c| c.listing()).collect();
        ModelInfo {
            name: m.model.clone(),
            caps: api_caps(m),
            max_context_tokens: m.max_context_tokens,
            max_output_tokens,
            support,
            architecture: m.architecture.clone(),
            embedding_dim: m.embedding_dim,
            sampling_parameters,
            speech_modes,
        }
    }
}

/// Derive the [`CapSet`] from a manifest's action shapes.
pub fn api_caps(m: &Manifest) -> CapSet {
    let chat = m.actions.iter().any(|a| {
        a.name == "generate"
            && a.streaming
            && a.params.iter().any(|p| matches!(p.name.as_str(), "prompt" | "messages" | "text"))
            && a.outputs.iter().any(|o| o.media == Media::Text)
    });
    let embeddings = m.actions.iter().any(|a| a.name == "embed" && a.params.iter().any(|p| p.name == "text"));
    let image = text2image_action(m).is_some();
    let tools = chat && m.actions.iter().any(|a| a.name == "generate" && a.params.iter().any(|p| p.name == "tools"));
    // The same rule the chat bridge refuses media by (`crate::bridge::refuse_unread_media`).
    let generate = m.actions.iter().find(|a| a.name == "generate").filter(|_| chat);
    let declares = |name: &str| generate.is_some_and(|a| a.inputs.iter().any(|b| b.name == name));
    let max_images = (0..capability::blob::MAX_IMAGES).take_while(|&i| declares(&capability::blob::image_key(i))).count();
    let audio_input = declares("audio");
    let transcription = m.actions.iter().any(|a| {
        a.name == "transcribe"
            && a.inputs.iter().any(|b| b.name == "audio" && b.media == Media::Audio)
            && a.outputs.iter().any(|o| o.media == Media::Text)
    });
    let speech = speech_actions(m).next().is_some();
    let speech_reference = speech_actions(m).any(|a| a.speech.as_ref().is_some_and(|c| c.reference.is_some()));
    let video = m.actions.iter().any(|a| a.video.as_ref().is_some_and(|c| c.sellable && c.clip_input.is_none()));
    let structured_output = chat && generate.is_some_and(|a| a.params.iter().any(|p| p.name == crate::sampling::RESPONSE_FORMAT_PARAM));
    let document_understanding = m.presentation.task_tags.iter().any(|t| t == capability::presentation::task::DOCUMENT_UNDERSTANDING);
    CapSet { chat, tools, max_images, audio_input, embeddings, image, transcription, speech, speech_reference, video, structured_output, document_understanding }
}

/// Does `provider` expose a model with capabilities `caps`?
pub fn exposes(provider: Provider, caps: CapSet) -> bool {
    match provider {
        // The Anthropic Messages API is chat-only.
        Provider::Anthropic => caps.chat,
        // OpenAI/OpenRouter carry chat, embeddings, image generation and
        // transcription.
        Provider::OpenAI | Provider::OpenRouter => caps.any(),
    }
}

/// The models `provider` exposes, sorted by name - the input to every `/models`
/// response.
pub fn exposed(exec: &Executor, provider: Provider) -> Vec<ModelInfo> {
    let mut out: Vec<ModelInfo> = exec.manifests().iter().map(ModelInfo::of).filter(|info| exposes(provider, info.caps)).collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Is `model` exposed by `provider`? (drives `GET /models/{id}` 404s)
pub fn is_exposed(exec: &Executor, provider: Provider, model: &str) -> bool {
    exec.manifests().iter().any(|m| m.model == model && exposes(provider, api_caps(m)))
}

/// Resolve a chat request's `model` string: is there a manifest whose `model == id`
/// AND that advertises the chat capability? Chat dispatch (the `generate` action)
/// gates on this — an unknown or non-chat model is a `model_not_found`.
///
/// Takes the manifest SNAPSHOT, not the `Executor`: `Executor::manifests()` deep-
/// clones the whole catalog (every `ActionSpec`, param and help string), and the
/// OpenRouter candidate walk calls a resolver once per candidate id — so each
/// handler fetches the snapshot ONCE per request and the walk borrows it, instead
/// of paying a full catalog clone per candidate on the concurrent serving path.
pub fn resolve_chat(manifests: &[Manifest], model: &str) -> bool {
    manifests.iter().any(|m| m.model == model && api_caps(m).chat)
}

/// [`resolve_chat`] for a text request that may carry a `suffix`: `Some` when
/// `model` serves text, holding whether its `generate` action declares
/// `suffix` (fill-in-the-middle).
pub fn resolve_text(manifests: &[Manifest], model: &str) -> Option<bool> {
    let m = manifests.iter().find(|m| m.model == model && api_caps(m).chat)?;
    Some(m.actions.iter().any(|a| a.name == "generate" && a.params.iter().any(|p| p.name == "suffix")))
}

/// Resolve an embeddings request's `model` string: is there a manifest whose
/// `model == id` AND that advertises the embeddings capability? The `/embeddings`
/// dispatch (the `embed` action) gates on this — an unknown or non-embeddings model
/// is a `model_not_found`. Snapshot-taking — see [`resolve_chat`].
pub fn resolve_embed(manifests: &[Manifest], model: &str) -> bool {
    manifests.iter().any(|m| m.model == model && api_caps(m).embeddings)
}

/// Resolve a transcription request's `model` string: `Some` when there is a
/// manifest whose `model == id` that advertises transcription, holding whether
/// its `transcribe` action declares a `language` param (so a requested language
/// is passed only to a model that takes one). Snapshot-taking - see
/// [`resolve_chat`].
pub fn resolve_transcription(manifests: &[Manifest], model: &str) -> Option<bool> {
    let m = manifests.iter().find(|m| m.model == model && api_caps(m).transcription)?;
    Some(m.actions.iter().any(|a| a.name == "transcribe" && a.params.iter().any(|p| p.name == "language")))
}

/// The actions that realise text to speech, in manifest order: each declares where a speech request's fields go
/// (its [`capability::speech::SpeechContract`]) and returns an `audio` blob.
pub fn speech_actions(m: &Manifest) -> impl Iterator<Item = &capability::ActionSpec> {
    m.actions.iter().filter(|a| a.speech.is_some() && a.outputs.iter().any(|o| o.name == "audio" && o.media == Media::Audio))
}

/// Resolve a speech request's `model` string to the model id, when a manifest whose `model == id` advertises speech.
/// Which of its actions serves the request is [`speech_action_for`]'s answer. Snapshot-taking - see [`resolve_chat`].
pub fn resolve_speech(manifests: &[Manifest], model: &str) -> Option<String> {
    manifests.iter().find(|m| m.model == model).filter(|m| speech_actions(m).next().is_some()).map(|m| m.model.clone())
}

/// The speech action of `m` that serves `request`: of those whose contract has a place for everything the request
/// carries, the one that leaves the fewest of its own ways of steering the voice unused, the first in manifest order
/// on a tie. `Err` says, in the request's terms, what the model's speech actions can take instead.
pub fn speech_action_for(m: &Manifest, request: capability::speech::SpeechRequest) -> Result<&capability::ActionSpec, String> {
    let fitting = speech_actions(m).filter(|a| a.speech.as_ref().is_some_and(|c| c.fits(request)));
    if let Some(best) = fitting.min_by_key(|a| a.speech.as_ref().map_or(usize::MAX, |c| c.unused(request))) {
        return Ok(best);
    }
    Err(speech_refusal(m, request))
}

/// Why no speech action of `m` fits `request`, in the request's own field names: the first thing the request
/// carries that none of them takes, or the first thing they all need that it lacks.
fn speech_refusal(m: &Manifest, request: capability::speech::SpeechRequest) -> String {
    use capability::speech::Transcript;
    let contracts: Vec<&capability::speech::SpeechContract> = speech_actions(m).filter_map(|a| a.speech.as_ref()).collect();
    let model = &m.model;
    let any = |f: &dyn Fn(&capability::speech::SpeechContract) -> bool| contracts.iter().any(|c| f(c));
    if request.instructions && !any(&|c| c.instructions.is_some()) {
        return format!("'instructions' is not supported by model '{model}': none of its speech actions takes a description of the voice");
    }
    if request.voice && !any(&|c| c.voice.is_some()) {
        return format!("'voice' is not supported by model '{model}': it has no preset voices to choose from");
    }
    if request.reference && !any(&|c| c.reference.is_some()) {
        return format!("'input_references' is not supported by model '{model}': it does not imitate a recorded voice");
    }
    if !request.reference && !any(&|c| c.reference.is_none()) {
        return format!("model '{model}' speaks only in a recorded voice: send the recording to imitate as an input_audio part of 'input_references'");
    }
    let reads_transcript = |c: &capability::speech::SpeechContract| c.reference.as_ref().is_some_and(|r| r.transcript != Transcript::None);
    if request.transcript && !any(&reads_transcript) {
        return format!("model '{model}' does not read a reference transcript: send 'input_references' without its text part");
    }
    let needs_transcript = |c: &capability::speech::SpeechContract| c.reference.as_ref().is_some_and(|r| matches!(r.transcript, Transcript::Required(_)));
    if request.reference && !request.transcript && any(&needs_transcript) {
        return format!("model '{model}' needs the recording's transcript: add what it says as a text part of 'input_references'");
    }
    format!("model '{model}' has no speech action that takes this combination of 'input_references', 'instructions' and 'voice'; send them separately")
}

/// Resolve an image request's `model` string to the **action name** to invoke: is
/// there a manifest whose `model == id` that advertises the image capability, and if
/// so, which action realises a text-to-image (the one to dispatch for
/// `/images/generations`)? `None` on an unknown or non-image model (a
/// `model_not_found`). The action is picked by shape — nothing is hard-coded per
/// model — so any model exposing a text→image action serves here (z-image/flux2 name
/// it `text2image`). Snapshot-taking — see [`resolve_chat`].
pub fn resolve_image(manifests: &[Manifest], model: &str) -> Option<String> {
    manifests.iter().find(|m| m.model == model && api_caps(m).image).and_then(text2image_action)
}

/// Whether `model`'s text-to-image `action` draws a `width` x `height` image:
/// each of its `width`/`height` params that declares a bound must hold the
/// requested value. `Err` names the dimension and the bound, what a client
/// can act on; nothing about the model's internals.
pub fn image_size_fits(manifests: &[Manifest], model: &str, action: &str, width: u32, height: u32) -> Result<(), String> {
    let Some(spec) = manifests.iter().find(|m| m.model == model).and_then(|m| m.actions.iter().find(|a| a.name == action)) else {
        return Ok(());
    };
    for (name, value) in [("width", width), ("height", height)] {
        let Some(p) = spec.params.iter().find(|p| p.name == name) else { continue };
        let v = value as f64;
        match (p.min, p.max) {
            (Some(lo), Some(hi)) if lo == hi && v != lo => return Err(format!("{model} draws images of {name} {lo} only, not {value}")),
            (Some(lo), _) if v < lo => return Err(format!("{model} draws images of {name} at least {lo}, not {value}")),
            (_, Some(hi)) if v > hi => return Err(format!("{model} draws images of {name} at most {hi}, not {value}")),
            _ => {}
        }
    }
    Ok(())
}

/// Strip a leading `"<segment>/"` provider namespace from an OpenRouter-style model
/// id: `anything/qwen3-4b` -> `Some("qwen3-4b")`, `openai/gpt-4o` -> `Some("gpt-4o")`.
/// Only the FIRST segment is removed (`a/b/c` -> `b/c`). Returns `None` when there is
/// no `'/'` or the remainder would be empty (so `qwen3-4b` and `foo/` both yield None).
pub fn strip_provider_prefix(model: &str) -> Option<&str> {
    model.split_once('/').map(|(_, rest)| rest).filter(|s| !s.is_empty())
}

/// The ordered list of candidate local model ids to try for `provider` + request
/// `body`. On OpenAI/Anthropic this is exactly the primary `model` (exact match only).
/// On OpenRouter it is, in order:
/// - the primary `model`, then its prefix-stripped form;
/// - then, if a `models` fallback array is present, each entry followed by its
///   prefix-stripped form.
///
/// Exact match always precedes the stripped form of the same id, and the primary
/// `model` (both forms) is always tried before any `models` fallback entry.
///
/// A legacy short name (e.g. `"mock"`) is a deprecation, not a second id: every
/// pushed id also tries its canonical `brain/<name>` form immediately after the
/// literal, so an old client keeps working with no change to `Manifest.model`
/// itself (see `modelref::alias`'s module docs).
fn candidates(provider: Provider, body: &Value) -> Vec<String> {
    let openrouter = provider == Provider::OpenRouter;
    let mut out: Vec<String> = Vec::new();
    let mut push = |id: &str| {
        if id.is_empty() {
            return;
        }
        out.push(id.to_string());
        if let Some(canon) = brain_modelref::alias::canonical(id) {
            out.push(canon.to_string());
        }
        if openrouter {
            if let Some(stripped) = strip_provider_prefix(id) {
                out.push(stripped.to_string());
            }
        }
    };
    if let Some(m) = body.get("model").and_then(|v| v.as_str()) {
        push(m);
    }
    if openrouter {
        if let Some(arr) = body.get("models").and_then(|v| v.as_array()) {
            for m in arr.iter().filter_map(|v| v.as_str()) {
                push(m);
            }
        }
    }
    out
}

/// Resolve a request's `model` to a concrete local catalog id using `resolve` (the
/// per-capability lookup, returning `Some(extra)` on a hit — `()` for chat/embeddings,
/// the text-to-image action name for images). Walks [`candidates`] in order and
/// returns the first `(resolved_id, extra)` that resolves, or `None` (a
/// `model_not_found`). This is where OpenRouter's prefix-strip + `models` fallback
/// live; OpenAI/Anthropic reduce to a single exact-match lookup of the primary `model`.
pub fn resolve_model<T, F: Fn(&str) -> Option<T>>(provider: Provider, body: &Value, resolve: F) -> Option<(String, T)> {
    candidates(provider, body).into_iter().find_map(|id| resolve(&id).map(|extra| (id, extra)))
}

/// The pure text-to-image action of an image manifest: emits an `Image` output,
/// takes a `prompt` param, and requires NO input blob (so image-editing actions like
/// `image2image`/`inpaint`/`outpaint`, which need a source image, are skipped).
fn text2image_action(m: &Manifest) -> Option<String> {
    m.actions
        .iter()
        .find(|a| {
            a.outputs.iter().any(|o| o.media == Media::Image)
                && a.params.iter().any(|p| p.name == "prompt")
                && !a.inputs.iter().any(|b| b.required)
        })
        .map(|a| a.name.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn legacy_short_name_resolves_via_its_canonical_alias() {
        // A catalog holding only the canonical id -- a client still sending the
        // old bare "mock" must still resolve, without Manifest.model ever being
        // anything but "brain/mock".
        let body = json!({"model": "mock"});
        let resolve = |id: &str| (id == "brain/mock").then_some(());
        let got = resolve_model(Provider::Anthropic, &body, resolve);
        assert_eq!(got, Some(("brain/mock".to_string(), ())));
    }

    #[test]
    fn canonical_name_resolves_directly_with_no_alias_hop() {
        let body = json!({"model": "brain/mock"});
        let resolve = |id: &str| (id == "brain/mock").then_some(());
        let got = resolve_model(Provider::Anthropic, &body, resolve);
        assert_eq!(got, Some(("brain/mock".to_string(), ())));
    }

    #[test]
    fn unknown_name_with_no_alias_does_not_resolve() {
        let body = json!({"model": "totally-unknown"});
        let resolve = |id: &str| (id == "brain/mock").then_some(());
        assert_eq!(resolve_model(Provider::Anthropic, &body, resolve), None);
    }
}
