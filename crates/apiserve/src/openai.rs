// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The OpenAI-compatible surface: `POST /chat/completions` and the legacy raw-prompt
//! `POST /completions` (both non-streaming and SSE token streaming, `suffix` on the
//! latter for fill-in-the-middle), embeddings and image generation. Both text
//! routes dispatch to the shared executor's `generate` action via [`crate::bridge`].
//! The OpenRouter surface reuses [`handle_chat`] with `native = true` (adds
//! `native_finish_reason` + `system_fingerprint`).

use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use capability::Invocation;
use serde_json::{json, Value};
use std::convert::Infallible;
use uuid::Uuid;

use residency::Supply;

use crate::trace::CallerExt;
use crate::bridge::{self, StreamMsg};
use crate::catalog;
use crate::error::ApiError;
use crate::models::CREATED_UNIX;
use crate::png;
use crate::state::AppState;
use crate::surface::Provider;

/// OpenAI chat/embeddings/image/transcription routes (merged onto the shared
/// `/models` router).
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/embeddings", post(embeddings))
        .route("/v1/images/generations", post(images_generations))
        .route("/images/generations", post(images_generations))
        .route("/v1/audio/transcriptions", post(crate::audio::transcriptions))
        .route("/audio/transcriptions", post(crate::audio::transcriptions))
        .route("/v1/audio/speech", post(crate::speech::speech))
        .route("/audio/speech", post(crate::speech::speech))
}

/// `POST /chat/completions` — real chat (non-stream + SSE) on the OpenAI dialect.
async fn chat_completions(State(state): State<AppState>, caller: CallerExt, body: Bytes) -> Response {
    let state = state.scoped(caller);
    handle_chat(state, body, false).await
}

/// `POST /completions` — a raw-prompt completion (no chat template); `suffix`
/// makes it fill-in-the-middle on a model whose vocabulary has the FIM tokens.
async fn completions(State(state): State<AppState>, caller: CallerExt, body: Bytes) -> Response {
    let state = state.scoped(caller);
    handle_generate(state, body, TextSurface::Completion).await
}

/// `POST /v1/embeddings` — real embeddings on the OpenAI dialect (shared with
/// OpenRouter via [`handle_embeddings`]).
async fn embeddings(State(state): State<AppState>, caller: CallerExt, body: Bytes) -> Response {
    let state = state.scoped(caller);
    handle_embeddings(state, body).await
}

/// `POST /v1/images/generations` — real image generation (non-stream + SSE),
/// shared with OpenRouter via [`handle_images`].
async fn images_generations(State(state): State<AppState>, caller: CallerExt, body: Bytes) -> Response {
    let state = state.scoped(caller);
    handle_images(state, body).await
}

/// How the embedding vector is serialized in the response.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EncodingFormat {
    /// A JSON array of floats (OpenAI default).
    Float,
    /// A base64 string of the little-endian f32 bytes.
    Base64,
}

/// A parsed `CreateEmbeddingRequest`: the resolved model, the input strings (one
/// per requested embedding), the wire format, and an optional truncation width.
struct EmbeddingRequest {
    model: String,
    inputs: Vec<String>,
    encoding_format: EncodingFormat,
    dimensions: Option<usize>,
    /// Brain extension: the task instruction of an asymmetric (query) embedding.
    instruction: Option<String>,
    /// Brain extension: truncate each input to this many tokens (0 or absent: the model's own limit).
    max_tokens: Option<i64>,
}

/// The `embed` call for one input: the text, and the instruction and token bound
/// the request carried when it carried any.
fn embed_invocation(req: &EmbeddingRequest, text: &str) -> Invocation {
    let mut call = Invocation::new().set("text", json!(text));
    if let Some(instruction) = &req.instruction {
        call = call.set("instruction", json!(instruction));
    }
    if let Some(max_tokens) = req.max_tokens {
        call = call.set("max_tokens", json!(max_tokens));
    }
    call
}

/// One `embed` call per input of `req`, each admitted against the resolved model's own `embed` spec.
fn embed_calls(state: &AppState, req: &EmbeddingRequest) -> Result<Vec<bridge::Admitted>, ApiError> {
    req.inputs.iter().map(|text| bridge::admit(state, &req.model, "embed", embed_invocation(req, text), bridge::Naming::Params)).collect()
}

/// Parse + validate a `CreateEmbeddingRequest`. `input` accepts a single string or
/// an array of strings; a token-array input (array of ints, or array of int arrays)
/// is a 400 with a clear message — brain has no tokenizer at this layer to decode
/// it. `model` is required. `encoding_format` is `float` (default) or `base64`;
/// `dimensions`, if given, must be a positive integer.
fn parse_embedding_request(provider: Provider, body: &Value) -> Result<EmbeddingRequest, ApiError> {
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::invalid_request(provider, "'model' is required"))?
        .to_string();

    let inputs = match body.get("input") {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::String(_)) => return Err(ApiError::invalid_request(provider, "'input' string must not be empty")),
        Some(Value::Array(a)) if a.is_empty() => return Err(ApiError::invalid_request(provider, "'input' array must not be empty")),
        // Each input is one job: OpenAI's own bound, so a body of a million
        // one-letter strings is not a million jobs.
        Some(Value::Array(a)) if a.len() > MAX_EMBEDDING_INPUTS => {
            return Err(ApiError::invalid_request(provider, format!("'input' holds at most {MAX_EMBEDDING_INPUTS} strings")))
        }
        Some(Value::Array(a)) => {
            if a.iter().all(|x| x.is_string()) {
                let strs: Vec<String> = a.iter().map(|x| x.as_str().unwrap_or_default().to_string()).collect();
                if strs.iter().any(|s| s.is_empty()) {
                    return Err(ApiError::invalid_request(provider, "'input' strings must not be empty"));
                }
                strs
            } else if a.iter().all(|x| x.is_number() || x.is_array()) {
                // Array of tokens (or array of token arrays): brain has no tokenizer
                // at the API layer to turn ids back into text.
                return Err(ApiError::invalid_request(provider, "token-array 'input' is not supported; pass text as a string or array of strings"));
            } else {
                return Err(ApiError::invalid_request(provider, "'input' must be a string or an array of strings"));
            }
        }
        Some(_) => return Err(ApiError::invalid_request(provider, "'input' must be a string or an array of strings")),
        None => return Err(ApiError::invalid_request(provider, "'input' is required")),
    };

    let encoding_format = match body.get("encoding_format") {
        None | Some(Value::Null) => EncodingFormat::Float,
        Some(Value::String(s)) if s == "float" => EncodingFormat::Float,
        Some(Value::String(s)) if s == "base64" => EncodingFormat::Base64,
        Some(_) => return Err(ApiError::invalid_request(provider, "'encoding_format' must be \"float\" or \"base64\"")),
    };

    let dimensions = match body.get("dimensions") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v.as_i64().filter(|&n| n >= 1).ok_or_else(|| ApiError::invalid_request(provider, "'dimensions' must be a positive integer"))?;
            Some(n as usize)
        }
    };

    let instruction = match body.get("instruction") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(_) => return Err(ApiError::invalid_request(provider, "'instruction' must be a non-empty string")),
    };
    let max_tokens = match body.get("max_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_i64().filter(|&n| n >= 0).ok_or_else(|| ApiError::invalid_request(provider, "'max_tokens' must be a non-negative integer"))?),
    };

    Ok(EmbeddingRequest { model, inputs, encoding_format, dimensions, instruction, max_tokens })
}

/// Read the mean-pooled embedding vector from an `embed` [`capability::Outcome`]:
/// the `mean` output is a JSON array of f32 (length = the model's `d_model`).
fn read_mean(o: &capability::Outcome) -> Option<Vec<f32>> {
    let arr = o.outputs.get("mean")?.as_array()?;
    Some(arr.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect())
}

/// The embeddings handler shared by the OpenAI and OpenRouter surfaces. Both speak
/// the identical `CreateEmbeddingRequest`/`CreateEmbeddingResponse` grammar under
/// Bearer auth, so the provider only shapes the error bodies. Each input string is
/// dispatched as one `embed` job through [`bridge::submit`] (so admission → 429 is
/// enforced exactly as for chat), and every input's job is submitted CONCURRENTLY
/// so the executor's batch-by-model dispatch can group them into one `run_batch`;
/// the response collects one `data` entry per input, indexed in request order.
pub async fn handle_embeddings(state: AppState, body: Bytes) -> Response {
    let provider = state.provider;
    let body: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return ApiError::invalid_request(provider, format!("invalid JSON body: {e}")).into_response(),
    };
    let mut req = match parse_embedding_request(provider, &body) {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    // Resolve the model against the embeddings-capable manifests before dispatching. On
    // the OpenRouter surface this also strips a `"<provider>/"` prefix and walks a
    // `models` fallback array; OpenAI is exact-match only. The resolved local id
    // replaces the requested one for dispatch and the echoed response `model`.
    let manifests = state.exec.manifests(); // one catalog snapshot per request (see catalog::resolve_chat)
    match catalog::resolve_model(provider, &body, |id| catalog::resolve_embed(&manifests, id).then_some(())) {
        Some((id, ())) => req.model = id,
        None => match bridge::ensure_and_recheck(&state, provider, &req.model, |id| catalog::resolve_embed(&state.exec.manifests(), id).then_some(())).await {
            Ok(()) => {}
            Err(e) => return e.into_response(),
        },
    }

    // Submit ALL inputs concurrently (order preserved by position): the
    // executor batches by model, so N jobs in flight together can be grouped
    // into ONE `Instance::run_batch` call -- awaiting them one at a time in a
    // for-loop serialized the single most batchable workload on the API into N
    // sequential submit->admit->run round-trips and the dispatcher never saw a
    // batch. Admission (429) is still enforced per job by `bridge::submit`;
    // `try_join_all` returns the FIRST failure and drops (cancels) the
    // remaining futures, keeping the request's all-or-nothing semantics.
    // The call is held to the model's own `embed` contract (the bounds of `max_tokens`, a param the model does
    // not take) before any job exists, as `/v1/run` holds every call: a dialect route reaches the same action and
    // must not be a way around its ranges.
    let calls = match embed_calls(&state, &req) {
        Ok(calls) => calls,
        Err(e) => return e.into_response(),
    };
    let outcomes = match futures::future::try_join_all(calls.into_iter().map(|call| bridge::submit(&state, call))).await {
        Ok(o) => o,
        Err(e) => return e.into_response(),
    };

    let mut data: Vec<Value> = Vec::with_capacity(req.inputs.len());
    let mut prompt_tokens = 0i64;
    for (index, outcome) in outcomes.iter().enumerate() {
        let mut vector = match read_mean(outcome) {
            Some(v) if !v.is_empty() => v,
            _ => return ApiError::invalid_request(provider, "model did not return a 'mean' embedding vector").into_response(),
        };
        // `dimensions`: truncate to the first N dims (brain does NOT re-project);
        // asking for more dims than the model produces is a 400.
        if let Some(dims) = req.dimensions {
            if dims > vector.len() {
                return ApiError::invalid_request(provider, format!("'dimensions' ({dims}) exceeds the model's embedding length ({})", vector.len())).into_response();
            }
            vector.truncate(dims);
        }
        // OpenAI's embeddings are unit length (a dot product is the cosine), shortened ones included, so the
        // vector is normalized after any truncation. A zero vector stays zero.
        l2_normalize(&mut vector);
        // Usage is the count the encoder measured (its `tokens` output); a model that reports none fails the
        // request rather than being billed by an estimate.
        match outcome.outputs.get("tokens").and_then(|v| v.as_i64()).filter(|&n| n >= 0) {
            Some(n) => prompt_tokens += n,
            None => return ApiError::internal(provider, "the model did not report how many tokens it read").into_response(),
        }

        let embedding = match req.encoding_format {
            EncodingFormat::Float => json!(vector),
            EncodingFormat::Base64 => json!(events::bytes::encode_f32(&vector)),
        };
        data.push(json!({ "object": "embedding", "index": index, "embedding": embedding }));
    }

    let resp = json!({
        "object": "list",
        "data": data,
        "model": req.model,
        // OpenAI's embedding usage has only prompt_tokens + total_tokens (no
        // completion side); the two are equal for an encoder.
        "usage": { "prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens },
    });
    Json(resp).into_response()
}

/// Scales `v` to unit Euclidean length; a zero (or non-finite-norm) vector is left as it is.
fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        for x in v.iter_mut() {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
}

/// Which OpenAI text endpoint a `generate` request came through.
#[derive(Clone, Copy)]
enum TextSurface {
    /// `/chat/completions`; `native` adds OpenRouter's fields.
    Chat { native: bool },
    /// The legacy raw-prompt `/completions`.
    Completion,
}

impl TextSurface {
    fn parse(self, provider: Provider, body: &Value) -> Result<(String, Invocation, bool), ApiError> {
        match self {
            TextSurface::Chat { .. } => to_invocation(provider, body),
            TextSurface::Completion => to_completion_invocation(provider, body),
        }
    }

    fn body(self, model: &str, co: &bridge::ChatOutcome) -> Value {
        match self {
            TextSurface::Chat { native } => non_stream_body(model, co, native),
            TextSurface::Completion => completion_body(model, co),
        }
    }

    fn render_stream(self, src: bridge::EventStream, model: String, want_usage: bool) -> Response {
        match self {
            TextSurface::Chat { native } => render_chat_stream(src, model, native, want_usage),
            TextSurface::Completion => render_completion_stream(src, model, want_usage),
        }
    }
}

/// The chat handler shared by the OpenAI and OpenRouter surfaces. `native` adds
/// OpenRouter's `native_finish_reason` (the contract finish_reason, verbatim -
/// it may carry values the OpenAI enum collapses) and the
/// `system_fingerprint` its `ChatResult` requires.
pub async fn handle_chat(state: AppState, body: Bytes, native: bool) -> Response {
    handle_generate(state, body, TextSurface::Chat { native }).await
}

/// The members of the request's `chat_template_kwargs` that no dedicated parameter carries, as JSON text, or `None`
/// when there are none.
fn template_kwargs_beyond_the_known(body: &Value) -> Option<String> {
    const KNOWN: [&str; 4] = ["enable_thinking", "reasoning_effort", "template_flavor", "max_tiles"];
    let rest: serde_json::Map<String, Value> = body.get("chat_template_kwargs")?.as_object()?.iter().filter(|(k, _)| !KNOWN.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
    (!rest.is_empty()).then(|| Value::Object(rest).to_string())
}

/// `inv` with its `tools` as the client wrote the array. The parsed request keeps object members in sorted order, and a
/// chat template prints a tool schema member by member (`tool | tojson`), so the model would be shown `parameters`
/// before `type` where the client, and the model's training prompts, put `type` first.
fn with_tools_as_written(raw: &[u8], inv: Invocation) -> Invocation {
    #[derive(serde::Deserialize)]
    struct Written<'a> {
        #[serde(borrow, default)]
        tools: Option<&'a serde_json::value::RawValue>,
    }
    let written = serde_json::from_slice::<Written>(raw).ok().and_then(|w| w.tools).map(|t| t.get().trim()).filter(|t| t.starts_with('['));
    match written {
        Some(tools) if inv.get_str("tools").is_some() => inv.set("tools", json!(tools)),
        _ => inv,
    }
}

/// A `suffix` asks for fill-in-the-middle, which only a model whose `generate`
/// declares it can do; any other model is told so rather than handed a
/// parameter it would reject or ignore.
fn check_suffix(provider: Provider, inv: &Invocation, fim: bool) -> Result<(), ApiError> {
    if inv.get_str("suffix").is_some() && !fim {
        return Err(ApiError::invalid_request(provider, "'suffix' (fill-in-the-middle) is not supported by this model"));
    }
    Ok(())
}

/// Every OpenAI text route: parse the request for `surface`, resolve the model
/// against the chat-capable manifests, dispatch `generate` and answer in the
/// surface's own shape, streamed or not.
async fn handle_generate(state: AppState, body: Bytes, surface: TextSurface) -> Response {
    let provider = state.provider;
    let raw = body.clone();
    let body: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return ApiError::invalid_request(provider, format!("invalid JSON body: {e}")).into_response(),
    };
    // Media is decoded off the async workers, a few requests at a time
    // (`crate::preprocess`); a text-only request is parsed in place.
    let (body, parsed) = if crate::media::carries_media(&body) {
        match crate::preprocess::off_runtime(provider, move || {
            let parsed = surface.parse(provider, &body);
            (body, parsed)
        })
        .await
        {
            Ok(done) => done,
            Err(e) => return e.into_response(),
        }
    } else {
        let parsed = surface.parse(provider, &body);
        (body, parsed)
    };
    let (requested, inv, stream) = match parsed {
        Ok((requested, inv, stream)) => (requested, with_tools_as_written(&raw, inv), stream),
        Err(e) => return e.into_response(),
    };
    let want_usage = || body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|v| v.as_bool()).unwrap_or(false);

    // Resolve the model against the chat-capable manifests before dispatching. On the
    // OpenRouter surface this also strips a `"<provider>/"` prefix and walks a `models`
    // fallback array (see [`catalog::resolve_model`]); OpenAI is exact-match only.
    let manifests = state.exec.manifests(); // one catalog snapshot per request (see catalog::resolve_chat)
    match catalog::resolve_model(provider, &body, |id| catalog::resolve_text(&manifests, id)) {
        Some((model, fim)) => {
            if let Err(e) = check_suffix(provider, &inv, fim) {
                return e.into_response();
            }
            let call = match bridge::admit(&state, &model, "generate", inv, bridge::Naming::Chat) {
                Ok(call) => call,
                Err(e) => return e.into_response(),
            };
            if stream {
                // Admit BEFORE returning the SSE body - a shed request is a
                // plain 429, not an event-stream that immediately errors.
                match bridge::stream(&state, call).await {
                    Ok(src) => surface.render_stream(src, model, want_usage()),
                    Err(e) => e.into_response(),
                }
            } else {
                match bridge::submit(&state, call).await {
                    Ok(outcome) => Json(surface.body(&model, &bridge::read_chat_outcome(&outcome))).into_response(),
                    Err(e) => e.into_response(),
                }
            }
        }
        // Not already resident. Non-streaming blocks on the fetch (the plan's
        // accepted trade-off); streaming opens the SSE body immediately and
        // reports fetch progress as it happens (`stream_chat_with_autofetch`)
        // -- but only once classify() has ALREADY confirmed Fetchable with
        // zero I/O, so an Unknown/no-supplier model still never opens a
        // stream that would just immediately error.
        // A model fetched on the way is only known once it is resident, so
        // its `suffix` support is checked by the model itself.
        None if stream => match state.supplier_for_caller() {
            Some(supplier) if matches!(supplier.classify(&requested), Supply::Fetchable) => {
                match bridge::stream_with_autofetch(&state, supplier, &requested, "generate", inv, bridge::Naming::Chat, false) {
                    Ok(src) => surface.render_stream(src, requested, want_usage()),
                    Err(e) => e.into_response(),
                }
            }
            _ => ApiError::model_not_found(provider, &requested).into_response(),
        },
        None => match bridge::ensure_and_recheck(&state, provider, &requested, |id| catalog::resolve_text(&state.exec.manifests(), id)).await {
            Ok(fim) => {
                if let Err(e) = check_suffix(provider, &inv, fim) {
                    return e.into_response();
                }
                let outcome = match bridge::admit(&state, &requested, "generate", inv, bridge::Naming::Chat) {
                    Ok(call) => bridge::submit(&state, call).await,
                    Err(e) => Err(e),
                };
                match outcome {
                    Ok(outcome) => Json(surface.body(&requested, &bridge::read_chat_outcome(&outcome))).into_response(),
                    Err(e) => e.into_response(),
                }
            }
            Err(e) => e.into_response(),
        },
    }
}

/// Most local tiles a request may ask an image-tiling model for.
const MAX_TILES: i64 = 64;
/// The most strings one embeddings request embeds.
const MAX_EMBEDDING_INPUTS: usize = 2048;
/// Bounds enforced on `tools`/`tool_choice` before they ever reach the resident
/// model: a request body is otherwise unbounded attacker-controlled JSON, and
/// `tools` feeds straight into prompt construction (the `<tools>` block's byte
/// length is unbounded input to the tokenizer/model if left unchecked).
const MAX_TOOLS: usize = 128;
const MAX_TOOLS_BYTES: usize = 256 * 1024;
const MAX_TOOL_NAME_LEN: usize = 64;

/// Parse + validate an OpenAI chat request into `(model, invocation, stream)`.
/// Enforces `model`/`messages` present, rejects `n > 1` and every sampling
/// parameter brain cannot honour ([`crate::sampling`]), and enforces every
/// `tools`/`tool_choice`/`tool_call_id` INPUT BOUND (see [`validate_tools`]/
/// [`validate_tool_choice`]); builds the contract `generate` invocation, setting
/// `tools`/`tool_choice`/`enable_thinking` only when the request supplies them
/// (the same optional-param pattern as `stop`).
pub fn to_invocation(provider: Provider, body: &Value) -> Result<(String, Invocation, bool), ApiError> {
    let model = body.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).ok_or_else(|| ApiError::invalid_request(provider, "'model' is required"))?;
    let messages = body.get("messages").and_then(|v| v.as_array()).filter(|a| !a.is_empty()).ok_or_else(|| ApiError::invalid_request(provider, "'messages' must be a non-empty array"))?;
    crate::request_fields::refuse_unknown(provider, crate::request_fields::Dialect::chat(provider), body)?;
    if body.get("n").and_then(|v| v.as_i64()).unwrap_or(1) > 1 {
        return Err(ApiError::invalid_request(provider, "'n' > 1 is not supported"));
    }
    crate::sampling::refuse_unsupported_openai(provider, body, true)?;
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    // Every `role:"tool"` message must carry the `tool_call_id` it answers — a
    // client that omits it has sent a malformed request that would otherwise
    // silently misattribute the tool result; reject it up front.
    for (i, m) in messages.iter().enumerate() {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            let has_id = m.get("tool_call_id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).is_some();
            if !has_id {
                return Err(ApiError::invalid_request(provider, format!("messages[{i}]: a 'tool' message requires a non-empty 'tool_call_id'")));
            }
        }
    }

    // Flatten each message to the contract shape, preserving tool_calls/
    // tool_call_id/reasoning_content so a multi-turn tool-calling conversation
    // round-trips (see [`flatten_message`]).
    let msgs: Vec<Value> = messages.iter().map(flatten_message).collect();
    let mut inv = Invocation::new().set("messages", json!(serde_json::to_string(&msgs).unwrap_or_else(|_| "[]".into())));
    if let Some(n) = max_new(provider, body)? {
        inv = inv.set(crate::sampling::MAX_TOKENS_PARAM, json!(n));
    }
    let inv = crate::sampling::apply_token_capture(provider, body, crate::sampling::apply(provider, body, inv)?)?;
    let mut inv = crate::sampling::apply_response_format(provider, body, inv)?;
    if let Some(stop) = normalize_stop(body.get("stop")) {
        inv = inv.set("stop", json!(stop));
    }

    if let Some(tools) = body.get("tools").filter(|v| !v.is_null()) {
        validate_tools(provider, tools)?;
        inv = inv.set("tools", json!(serde_json::to_string(tools).unwrap_or_else(|_| "[]".into())));
    }
    if let Some(tc) = body.get("tool_choice").filter(|v| !v.is_null()) {
        validate_tool_choice(provider, tc)?;
        inv = inv.set("tool_choice", json!(serde_json::to_string(tc).unwrap_or_default()));
    }
    // `enable_thinking`: nested under `chat_template_kwargs` (the vLLM/SGLang
    // OpenAI-compatible extension point real Qwen3 tool-calling clients use) or,
    // tolerated, top-level.
    let enable_thinking = body
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .or_else(|| body.get("enable_thinking").and_then(|v| v.as_bool()));
    if let Some(et) = enable_thinking {
        inv = inv.set("enable_thinking", json!(et));
    }
    // `reasoning_effort` (Qwen3.8 xhigh/medium/low, Inkling 2's names or a
    // numeric level): same extension point as `enable_thinking` - nested under
    // `chat_template_kwargs` or, tolerated, top-level. A number travels as its
    // decimal text, which the template's typed effort reads as a level; the
    // value is validated downstream by the chat template renderer itself
    // (unknown values error with the template's own message). Any other JSON
    // type is the client's error, never dropped.
    let reasoning_effort = body.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")).or_else(|| body.get("reasoning_effort")).filter(|v| !v.is_null());
    match reasoning_effort {
        None => {}
        Some(Value::String(name)) => inv = inv.set("reasoning_effort", json!(name)),
        Some(Value::Number(level)) => inv = inv.set("reasoning_effort", json!(level.to_string())),
        Some(_) => return Err(ApiError::invalid_request(provider, "'reasoning_effort' must be a name (\"low\", \"high\", ...) or a number")),
    }
    // `max_tiles`: the most local tiles a model that reads an image in tiles may cut it into (`0` reads the whole image as one
    // view, the cheap reading); the same extension point as the kwargs above. A model that does not tile ignores it.
    let max_tiles = body.get("chat_template_kwargs").and_then(|k| k.get("max_tiles")).or_else(|| body.get("max_tiles")).filter(|v| !v.is_null());
    if let Some(v) = max_tiles {
        let n = v.as_i64().filter(|n| (0..=MAX_TILES).contains(n)).ok_or_else(|| ApiError::invalid_request(provider, format!("'max_tiles' must be an integer in 0..={MAX_TILES}")))?;
        inv = inv.set("max_tiles", json!(n));
    }
    // `template_flavor` (which upstream chat template the resident renders,
    // and with it the tool-call wire form): same extension point as the other
    // chat-template kwargs - nested under `chat_template_kwargs` or,
    // tolerated, top-level. Unset stays unset: the flavor default belongs to
    // the resident model (a Qwen3.8 model defaults its own flavor), not to
    // this API surface. The value is validated downstream by the request
    // parser (unknown values error with a template_flavor message).
    let template_flavor = body
        .get("chat_template_kwargs")
        .and_then(|k| k.get("template_flavor"))
        .and_then(|v| v.as_str())
        .or_else(|| body.get("template_flavor").and_then(|v| v.as_str()));
    if let Some(tf) = template_flavor {
        inv = inv.set("template_flavor", json!(tf));
    }

    // Any other `chat_template_kwargs` member is a variable of the model's own chat template (Ripple's
    // `clear_thinking`): handed on whole, for a model that declares `chat_template_kwargs` to read, and refused by
    // one that does not, never dropped.
    if let Some(extra) = template_kwargs_beyond_the_known(body) {
        inv = inv.set("chat_template_kwargs", json!(extra));
    }

    // image_url/input_audio content parts' REAL bytes -- flatten_message's
    // own "content" (message_content) now preserves a lightweight, payload-
    // stripped typed marker for the chat template's own placeholder
    // placement (see that function's doc), but the actual pixel/audio bytes
    // still only ever flow through here, into a blob -- see crate::media's
    // module doc. Attaching the blobs unconditionally is harmless for a
    // model whose generate action doesn't declare an "image"/"audio" input
    // (same as any unused blob passed over D-Bus).
    let mut media = crate::media::extract_openai(messages).map_err(|e| ApiError::invalid_request(provider, e))?;
    inv = media.attach_images(inv);
    if let Some(a) = media.audio {
        inv = inv.blob("audio", a);
    }

    Ok((model.to_string(), inv, stream))
}

/// Parse + validate an OpenAI legacy completion request into `(model,
/// invocation, stream)`: one text `prompt` (a string, or an array holding one),
/// continued raw - no chat template - and `suffix`, when present, for
/// fill-in-the-middle. Several prompts, token-id prompts, `n`/`best_of` above
/// one, `echo` and `logprobs` are refused by name, as is every sampling
/// parameter brain cannot honour ([`crate::sampling`]).
fn to_completion_invocation(provider: Provider, body: &Value) -> Result<(String, Invocation, bool), ApiError> {
    let model = body.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).ok_or_else(|| ApiError::invalid_request(provider, "'model' is required"))?;
    let prompt = match body.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap_or_default().to_string(),
        Some(Value::Array(a)) if a.iter().all(Value::is_string) => {
            return Err(ApiError::invalid_request(provider, "'prompt' with more than one prompt is not supported; send one request per prompt"))
        }
        Some(Value::Array(_)) => return Err(ApiError::invalid_request(provider, "token-id 'prompt' is not supported; pass the prompt as text")),
        Some(Value::Null) | None => return Err(ApiError::invalid_request(provider, "'prompt' is required")),
        Some(_) => return Err(ApiError::invalid_request(provider, "'prompt' must be a string")),
    };
    crate::request_fields::refuse_unknown(provider, crate::request_fields::Dialect::OpenAiCompletion, body)?;
    for name in ["n", "best_of"] {
        if body.get(name).and_then(|v| v.as_i64()).unwrap_or(1) > 1 {
            return Err(ApiError::invalid_request(provider, format!("'{name}' > 1 is not supported")));
        }
    }
    if body.get("echo").and_then(|v| v.as_bool()).unwrap_or(false) {
        return Err(ApiError::invalid_request(provider, "'echo' is not supported"));
    }
    crate::sampling::refuse_unsupported_openai(provider, body, false)?;
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let inv = Invocation::new().set("prompt", json!(prompt)).set("chat", json!(false)).set(crate::sampling::MAX_TOKENS_PARAM, json!(max_new(provider, body)?.unwrap_or(COMPLETIONS_DEFAULT_MAX_TOKENS)));
    let mut inv = crate::sampling::apply_response_format(provider, body, crate::sampling::apply(provider, body, inv)?)?;
    if let Some(stop) = normalize_stop(body.get("stop")) {
        inv = inv.set("stop", json!(stop));
    }
    match body.get("suffix") {
        None | Some(Value::Null) => {}
        Some(Value::String(suffix)) => inv = inv.set("suffix", json!(suffix)),
        Some(_) => return Err(ApiError::invalid_request(provider, "'suffix' must be a string")),
    }
    Ok((model.to_string(), inv, stream))
}

/// INPUT BOUNDS on the `tools` array: must be an array, at most [`MAX_TOOLS`]
/// entries, at most [`MAX_TOOLS_BYTES`] serialized bytes, and every element's
/// `function.name` a non-empty string of at most [`MAX_TOOL_NAME_LEN`]
/// characters. Enforced BEFORE the array ever reaches the resident model /
/// prompt renderer.
pub(crate) fn validate_tools(provider: Provider, tools: &Value) -> Result<(), ApiError> {
    let arr = tools.as_array().ok_or_else(|| ApiError::invalid_request(provider, "'tools' must be an array"))?;
    if arr.len() > MAX_TOOLS {
        return Err(ApiError::invalid_request(provider, format!("'tools' must not have more than {MAX_TOOLS} entries")));
    }
    let bytes = serde_json::to_vec(tools).map(|v| v.len()).unwrap_or(usize::MAX);
    if bytes > MAX_TOOLS_BYTES {
        return Err(ApiError::invalid_request(provider, format!("'tools' payload must not exceed {MAX_TOOLS_BYTES} bytes")));
    }
    for (i, t) in arr.iter().enumerate() {
        let name = t.get("function").and_then(|f| f.get("name"));
        let ok = matches!(name, Some(Value::String(s)) if !s.is_empty() && s.chars().count() <= MAX_TOOL_NAME_LEN);
        if !ok {
            return Err(ApiError::invalid_request(
                provider,
                format!("'tools[{i}].function.name' must be a non-empty string of at most {MAX_TOOL_NAME_LEN} characters"),
            ));
        }
    }
    Ok(())
}

/// INPUT BOUNDS on `tool_choice`: `"auto"` | `"none"` | `"required"`, or
/// `{"type":"function","function":{"name":<non-empty string>}}` — any other shape
/// is a 400 rather than being forwarded verbatim to the resident.
pub(crate) fn validate_tool_choice(provider: Provider, tc: &Value) -> Result<(), ApiError> {
    let ok = match tc {
        Value::String(s) => s == "auto" || s == "none" || s == "required",
        Value::Object(o) => {
            o.get("type").and_then(|v| v.as_str()) == Some("function")
                && matches!(o.get("function").and_then(|f| f.get("name")), Some(Value::String(s)) if !s.is_empty())
        }
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(ApiError::invalid_request(
            provider,
            "'tool_choice' must be \"auto\", \"none\", \"required\", or {\"type\":\"function\",\"function\":{\"name\":...}}",
        ))
    }
}

/// `max_tokens` (or the newer `max_completion_tokens`), `None` when the
/// request sets neither. For chat completions the API defines no default:
/// the reply runs until it ends its turn or the context is full, and the
/// engine bounds it there. A fixed default cut such replies short with
/// `finish_reason: "length"` while the client had asked for no limit.
fn max_new(provider: Provider, body: &Value) -> Result<Option<i64>, ApiError> {
    for name in ["max_completion_tokens", "max_tokens"] {
        if let Some(v) = body.get(name).filter(|v| !v.is_null()) {
            return crate::sampling::max_tokens(provider, name, Some(v)).map(Some);
        }
    }
    Ok(None)
}

/// The legacy completions API's own default for an omitted `max_tokens`.
const COMPLETIONS_DEFAULT_MAX_TOKENS: i64 = 16;

/// Normalize OpenAI `stop` (string | array | null) to a JSON-array string, or `None`.
fn normalize_stop(v: Option<&Value>) -> Option<String> {
    match v {
        Some(Value::String(s)) => Some(serde_json::to_string(&vec![s.clone()]).unwrap_or_default()),
        Some(Value::Array(a)) if !a.is_empty() => Some(serde_json::to_string(a).unwrap_or_default()),
        _ => None,
    }
}

/// One OpenAI message → the contract `{role, content, reasoning_content?,
/// tool_calls?, tool_call_id?}` (`content` - see [`message_content`]; a
/// `tool_calls` element's `function.{name,arguments}` flattens to
/// `{id,name,arguments}` - the shape `crates/catalog/src/resident_llm.rs::
/// parse_chat_messages` reads). `role:"tool"` is now its OWN contract role
/// (no longer folded into `user`) so the resident's chat template renders it
/// as a `<tool_response>` turn.
fn flatten_message(m: &Value) -> Value {
    let role = match m.get("role").and_then(|v| v.as_str()).unwrap_or("user") {
        "system" | "developer" => "system",
        "assistant" => "assistant",
        "tool" => "tool",
        // anything else folds into the user turn.
        _ => "user",
    };
    let mut out = json!({ "role": role, "content": message_content(m.get("content")) });
    if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
        out["reasoning_content"] = json!(rc);
    }
    if let Some(id) = m.get("tool_call_id").and_then(|v| v.as_str()) {
        out["tool_call_id"] = json!(id);
    }
    // An answer's `sampled` blob, as the reply gave it: the model replays the answer as those ids (`data::replay`).
    if let Some(sampled) = m.get("sampled").filter(|v| role == "assistant" && v.is_object()) {
        out["sampled"] = sampled.clone();
    }
    if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()).filter(|a| !a.is_empty()) {
        let flat: Vec<Value> = calls
            .iter()
            .map(|c| {
                let id = c.get("id").and_then(|v| v.as_str()).unwrap_or_default();
                let name = c.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or_default();
                let arguments = match c.get("function").and_then(|f| f.get("arguments")) {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_default(),
                    None => "{}".to_string(),
                };
                json!({ "id": id, "name": name, "arguments": arguments })
            })
            .collect();
        out["tool_calls"] = json!(flat);
    }
    out
}

/// Flatten OpenAI message content (a string, or an array of typed parts) to text.
fn content_text(c: Option<&Value>) -> String {
    match c {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// The contract `content` for one message: [`content_text`]'s flattened
/// STRING when the original `content` is already a string, or an array with
/// ONLY `"text"` parts (byte-identical to this function's old always-flatten
/// behavior - every other model's own `messages` parser, and every
/// text-only client, sees no change at all); a NORMALIZED typed-part ARRAY
/// when `content` has any non-`"text"` part (`image_url`/`input_audio`/...).
///
/// **Real bug this closes**: this used to be [`content_text`]
/// unconditionally - ANY multimodal content part (`image_url`,
/// `input_audio`, ...) was silently dropped before the chat-templated
/// `messages` JSON was ever built, so `omni::caps::chat_prompt`'s
/// real Jinja template (which DOES detect typed parts and place
/// `<|vision_start|><|image_pad|><|vision_end|>` /
/// `<|audio_start|><|audio_pad|><|audio_end|>` at each part's own position -
/// see that function's doc) never actually saw a typed array in production,
/// only ever flattened text; verified by tracing this exact code path (not a
/// standalone probe) against a real captured agent request. Preserving the
/// array here is what lets `crate::mm::build_multimodal_prompt` expand each
/// medium's real embeddings IN PLACE at its own placeholder, instead of a
/// whole-block splice heuristic.
///
/// `input_audio` parts also get TWO additional keys, `"audio"` and
/// `"audio_url"` (additive - the original `"type"`/`"input_audio"` keys stay
/// untouched, so any other consumer of the raw shape is unaffected): read
/// directly off the real checkpoint's `chat_template.json`
/// ([model-store path]/omni/Qwen3-Omni-30B-A3B-Instruct/chat_template.json
/// at the time this was written), the template's own audio detection is
/// `content.type == 'audio' or 'audio' in content or 'audio_url' in
/// content` - none of which match OpenAI's real
/// `{"type":"input_audio","input_audio":{...}}` shape as sent by a real
/// OpenAI-compatible client (a coding agent included) as-is, so without this the
/// audio part would reach the template as a typed array yet still render as
/// NOTHING (silently falls through every `{%- elif %}` branch). `image_url`
/// parts need no such normalization: OpenAI's own `{"type":"image_url",
/// "image_url":{...}}` shape already satisfies `'image_url' in content`
/// unmodified.
fn message_content(c: Option<&Value>) -> Value {
    match c {
        Some(Value::Array(parts)) if parts.iter().any(|p| p.get("type").and_then(|t| t.as_str()) != Some("text")) => {
            Value::Array(parts.iter().map(normalize_content_part_for_template).collect())
        }
        other => json!(content_text(other)),
    }
}

/// One content part, normalized for the chat template's own typed-part
/// detection (see [`message_content`]'s doc for why `input_audio` needs an
/// extra key and `image_url`/`text` don't) AND stripped of its actual
/// pixel/audio PAYLOAD bytes: the template only ever checks part-KEY
/// membership and emits a FIXED placeholder literal (`<|vision_start|>
/// <|image_pad|><|vision_end|>` etc.) - never the url/data VALUE itself (read
/// directly off the real template text) - so carrying the real (often
/// multi-hundred-KB base64) payload through the `messages` JSON string
/// alongside the ALREADY-separately-extracted blob (`crate::media::
/// extract_openai`, still the real bytes' only consumer) would only double
/// the memory this request holds for no benefit.
fn normalize_content_part_for_template(p: &Value) -> Value {
    match p.get("type").and_then(|t| t.as_str()) {
        Some("image_url") => json!({ "type": "image_url", "image_url": {} }),
        Some("input_audio") => {
            // Keep "format" (small, harmless) if present; always drop "data"
            // (the real base64 payload).
            let format = p.get("input_audio").and_then(|a| a.get("format")).cloned();
            json!({ "type": "input_audio", "input_audio": { "format": format.unwrap_or(Value::Null) }, "audio": true, "audio_url": true })
        }
        _ => p.clone(),
    }
}

/// Map the contract `finish_reason` to OpenAI's enum. There is no `stop_sequence`,
/// `tool_choice_unmet` or `cancelled` in OpenAI; all are reported as `stop` (a
/// client enforcing a forced tool choice detects the unmet demand by the absent
/// `tool_calls`; the contract value itself stays visible under
/// `native_finish_reason`, which is the ONLY place an OpenAI-shaped client can
/// see that a reply was truncated by a cancel rather than finished). `tool_calls`
/// passes through unchanged (both the contract and OpenAI use that exact name).
fn finish_openai(fr: &str) -> &'static str {
    match fr {
        "length" => "length",
        "tool_calls" => "tool_calls",
        _ => "stop",
    }
}

/// The non-streaming `chat.completion` body. `co.tool_calls` non-empty emits
/// `message.tool_calls` ([`openai_tool_calls`]: `{id, type:"function",
/// function:{name, arguments}}`, `arguments` a JSON STRING) and sets
/// `message.content` to JSON `null` (never an empty string —
/// `ChatCompletionResponseMessage.content` is nullable specifically for a
/// tool-call-only turn).
fn non_stream_body(model: &str, co: &bridge::ChatOutcome, native: bool) -> Value {
    let fr = finish_openai(&co.finish);
    let content = if co.tool_calls.is_empty() { json!(co.text) } else { Value::Null };
    let mut message = json!({ "role": "assistant", "content": content, "refusal": Value::Null });
    if !co.reasoning.is_empty() {
        message["reasoning_content"] = json!(co.reasoning);
    }
    if !co.tool_calls.is_empty() {
        message["tool_calls"] = json!(openai_tool_calls(&co.tool_calls));
    }
    if let Some(sampled) = &co.sampled {
        message["sampled"] = sampled.clone();
    }
    let mut choice = json!({
        "index": 0,
        "message": message,
        "finish_reason": fr,
        "logprobs": Value::Null,
    });
    if native {
        // The CONTRACT finish_reason, verbatim - OpenRouter's
        // native_finish_reason exists precisely to carry provider-specific
        // values the OpenAI enum collapses (tool_choice_unmet, stop_sequence).
        choice["native_finish_reason"] = json!(co.finish);
    }
    let mut body = json!({
        "id": format!("chatcmpl-{}", Uuid::new_v4().simple()),
        "object": "chat.completion",
        "created": CREATED_UNIX,
        "model": model,
        "choices": [choice],
        "usage": usage(co.prompt_tokens, co.completion_tokens, co.reasoning_tokens, co.cached_tokens),
    });
    match co.system_fingerprint() {
        Some(fingerprint) => body["system_fingerprint"] = json!(fingerprint),
        // OpenRouter's ChatResult requires system_fingerprint (nullable).
        None if native => body["system_fingerprint"] = Value::Null,
        None => {}
    }
    attach_served(&mut body, co);
    attach_token_capture(&mut body, co);
    body
}

/// Add the sampled tokens a request asked for to a reply or a stream's
/// terminal chunk `frame`: `choices[0].logprobs.content` (OpenAI's shape, each
/// token named `token_id:<id>` because the server relays ids, not text pieces),
/// `choices[0].token_ids` and the top-level `prompt_token_ids` (vLLM's
/// extension names), and the top-level `policy_trace` ([`bridge::ChatOutcome::policy_trace`]).
/// Nothing is added for what was not asked.
fn attach_token_capture(frame: &mut Value, co: &bridge::ChatOutcome) {
    if let Some(trace) = co.policy_trace() {
        frame["policy_trace"] = trace;
    }
    if let Some(prompt) = &co.prompt_token_ids {
        frame["prompt_token_ids"] = json!(prompt);
    }
    if let Some(ids) = &co.completion_token_ids {
        frame["choices"][0]["token_ids"] = json!(ids);
    }
    if let Some(logprobs) = &co.logprobs {
        let ids = co.completion_token_ids.as_deref().unwrap_or_default();
        let content: Vec<Value> = logprobs
            .iter()
            .enumerate()
            .map(|(i, lp)| json!({ "token": ids.get(i).map_or_else(String::new, |id| format!("token_id:{id}")), "logprob": lp, "bytes": Value::Null, "top_logprobs": [] }))
            .collect();
        frame["choices"][0]["logprobs"] = json!({ "content": content, "refusal": Value::Null });
    }
}

/// Add the non-standard `brain` object (seed used, adapter that answered) to a
/// reply or to a stream's terminal chunk. Clients that validate against the
/// standard schema ignore unknown properties; a reproducing caller reads it.
fn attach_served(frame: &mut Value, co: &bridge::ChatOutcome) {
    if let Some(served) = co.served() {
        frame["brain"] = served;
    }
}

/// One `text_completion` object: the whole response, or one streamed frame
/// (the legacy endpoint streams the same shape). A raw completion never
/// carries tool calls, so the contract reason maps to `length` or `stop`.
fn completion_object(id: &str, model: &str, text: &str, finish: Option<&str>) -> Value {
    let finish = finish.map(|f| if f == "length" { "length" } else { "stop" });
    json!({
        "id": id,
        "object": "text_completion",
        "created": CREATED_UNIX,
        "model": model,
        "choices": [{ "text": text, "index": 0, "logprobs": Value::Null, "finish_reason": finish }],
    })
}

fn usage(prompt: i64, completion: i64, reasoning: i64, cached: Option<i64>) -> Value {
    let mut u = json!({ "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion });
    // OpenAI's name for the prompt tokens a prefix cache served; present whenever the model reports it, 0 included.
    if let Some(cached) = cached {
        u["prompt_tokens_details"] = json!({ "cached_tokens": cached });
    }
    // OpenAI's name for the share of the completion spent thinking.
    if reasoning > 0 {
        u["completion_tokens_details"] = json!({ "reasoning_tokens": reasoning });
    }
    u
}

/// The non-streaming `text_completion` body.
fn completion_body(model: &str, co: &bridge::ChatOutcome) -> Value {
    let mut body = completion_object(&format!("cmpl-{}", Uuid::new_v4().simple()), model, &co.text, Some(&co.finish));
    body["usage"] = usage(co.prompt_tokens, co.completion_tokens, 0, co.cached_tokens);
    attach_served(&mut body, co);
    body
}

/// The SSE `text_completion` stream: one frame per token delta, a terminal
/// frame carrying `finish_reason`, a usage-only frame (empty `choices`) when
/// `stream_options.include_usage`, then `data: [DONE]`. A failure is the same
/// named `error` event the chat stream sends.
fn render_completion_stream(mut src: bridge::EventStream, model: String, want_usage: bool) -> Response {
    use futures::StreamExt;
    let id = format!("cmpl-{}", Uuid::new_v4().simple());
    let events = async_stream::stream! {
        let (mut prompt, mut completion, mut cached) = (0i64, 0i64, None);
        let mut finish = String::from("stop");
        let mut saw_delta = false;
        let mut served = None;
        while let Some(msg) = src.next().await {
            match msg {
                StreamMsg::Delta(piece) => {
                    saw_delta = true;
                    yield Ok::<Event, Infallible>(Event::default().data(completion_object(&id, &model, &piece, None).to_string()));
                }
                StreamMsg::Event(_) | StreamMsg::Progress(..) => {}
                StreamMsg::Fetching(p) => yield Ok(Event::default().comment(p.comment_text())),
                StreamMsg::Done(outcome) => {
                    let co = bridge::read_chat_outcome(&outcome);
                    (prompt, completion, cached, finish) = (co.prompt_tokens, co.completion_tokens, co.cached_tokens, co.finish.clone());
                    // A resident that reports no token deltas still answers.
                    if !saw_delta && !co.text.is_empty() {
                        yield Ok(Event::default().data(completion_object(&id, &model, &co.text, None).to_string()));
                    }
                    served = co.served();
                }
                StreamMsg::Err(e) => {
                    yield Ok(Event::default().event("error").data(e.body().to_string()));
                    yield Ok(Event::default().data("[DONE]"));
                    return;
                }
            }
        }
        let mut last = completion_object(&id, &model, "", Some(&finish));
        if let Some(served) = served {
            last["brain"] = served;
        }
        yield Ok(Event::default().data(last.to_string()));
        if want_usage {
            let mut frame = completion_object(&id, &model, "", None);
            frame["choices"] = json!([]);
            frame["usage"] = usage(prompt, completion, 0, cached);
            yield Ok(Event::default().data(frame.to_string()));
        }
        yield Ok(Event::default().data("[DONE]"));
    };
    Sse::new(events.boxed()).keep_alive(KeepAlive::default()).into_response()
}

/// The internal `{id,name,arguments}` tool-call shape ([`bridge::ChatOutcome`]) →
/// OpenAI's `ChatCompletionMessageToolCall`: `{id, type:"function",
/// function:{name, arguments}}`. `arguments` is re-emitted verbatim as the
/// JSON-text string the resident produced — never re-parsed (the server relays
/// model output; it does not parse-and-execute tool calls).
fn openai_tool_calls(calls: &[Value]) -> Vec<Value> {
    calls
        .iter()
        .map(|c| {
            let id = c.get("id").and_then(|v| v.as_str()).unwrap_or_default();
            let name = c.get("name").and_then(|v| v.as_str()).unwrap_or_default();
            let arguments = c.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
            json!({ "id": id, "type": "function", "function": { "name": name, "arguments": arguments } })
        })
        .collect()
}

/// One streaming `chat.completion.chunk`. `finish` is the CONTRACT finish_reason
/// (streamed verbatim under `native_finish_reason`; mapped to OpenAI's enum for
/// `finish_reason` via [`finish_openai`]).
fn chunk(id: &str, model: &str, delta: Value, finish: Option<&str>, native: bool) -> Value {
    let fr = finish.map(finish_openai);
    let mut choice = json!({ "index": 0, "delta": delta, "finish_reason": fr });
    if native {
        choice["native_finish_reason"] = json!(finish);
    }
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": CREATED_UNIX,
        "model": model,
        "choices": [choice],
    })
}

/// A [`StreamMsg::Event`]'s neutral `{"kind":...}` payload (see
/// `resident_llm.rs::emit_chat_events`/`resident_mock.rs::generate_tool_call` for
/// the emitting side) → an OpenAI streaming `delta` fragment: `reasoning` becomes
/// `delta.reasoning_content`; `tool_call_start` becomes the first `delta.tool_calls`
/// chunk for that index (`id`+`type`+`function.name`+empty `function.arguments`);
/// `tool_call_args` becomes a later chunk carrying only `index`+`function.arguments`.
/// `tool_call_end` (OpenAI's wire format has no explicit per-call terminator — the
/// terminal `finish_reason:"tool_calls"` chunk covers it) and any unrecognized
/// `kind` (forward-compatible: ignored, not an error) yield no chunk. Deliberately
/// the ONLY path that builds `delta.reasoning_content`/`delta.tool_calls` — never
/// touches `delta.content` — so raw `<think>`/`<tool_call>` markup can never reach
/// a plain content delta (see [`StreamMsg`]'s doc comment).
fn event_delta(v: &Value) -> Option<Value> {
    match v.get("kind").and_then(|k| k.as_str())? {
        "reasoning" => Some(json!({ "reasoning_content": v.get("text").and_then(|t| t.as_str()).unwrap_or("") })),
        "tool_call_start" => Some(json!({
            "tool_calls": [{
                "index": v.get("index").and_then(|i| i.as_u64()).unwrap_or(0),
                "id": v.get("id").and_then(|i| i.as_str()).unwrap_or(""),
                "type": "function",
                "function": { "name": v.get("name").and_then(|n| n.as_str()).unwrap_or(""), "arguments": "" },
            }]
        })),
        "tool_call_args" => Some(json!({
            "tool_calls": [{
                "index": v.get("index").and_then(|i| i.as_u64()).unwrap_or(0),
                "function": { "arguments": v.get("text").and_then(|t| t.as_str()).unwrap_or("") },
            }]
        })),
        _ => None,
    }
}

// ============================================================ image generation

/// The whitelist of accepted `size` values → `(width, height)` in pixels. A request
/// size outside this set is a 400 (an arbitrary WxH could blow up a model's VRAM or
/// simply not be a supported latent grid). Covers the common OpenAI square/portrait/
/// landscape sizes; the default is `1024x1024`.
const IMAGE_SIZES: &[(&str, u32, u32)] = &[
    ("256x256", 256, 256),
    // Janus-Pro's only size (576 VQ-16 tokens).
    ("384x384", 384, 384),
    ("512x512", 512, 512),
    ("1024x1024", 1024, 1024),
    ("1024x1536", 1024, 1536),
    ("1536x1024", 1536, 1024),
    ("1024x1792", 1024, 1792),
    ("1792x1024", 1792, 1024),
];

/// The `size` values OpenAI's streaming image events accept in their `size` enum.
/// A requested size outside this set is reported as `"auto"` in the stream frames
/// (the response body itself never echoes a constrained `size`).
const STREAM_SIZES: &[&str] = &["1024x1024", "1024x1536", "1536x1024"];

/// A parsed OpenAI `CreateImageRequest`: the resolved model + prompt, how many
/// images, the resolved pixel size (+ its label), a base seed, and whether to stream.
struct ImageRequest {
    model: String,
    prompt: String,
    n: u32,
    width: u32,
    height: u32,
    size_label: String,
    /// `None` when the caller omitted it: each image's action then draws its
    /// own random seed.
    seed: Option<i64>,
    stream: bool,
    /// Non-standard, like `seed`: `"int8"` (default) or `"fp32"` — see
    /// `s3dit::caps`'s `precision` param (`Opts::hifi`). `None` when the
    /// caller omitted it, so the resident model's own default applies
    /// unchanged rather than this endpoint silently pinning one.
    precision: Option<String>,
}

/// Current Unix time (seconds) — the `created`/`created_at` the image responses carry.
fn now_unix() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(CREATED_UNIX)
}

/// Parse + validate a `CreateImageRequest`. `prompt` and `model` are required;
/// `n` defaults to 1 and must be 1..=10; `size` (default `1024x1024`) must be in
/// [`IMAGE_SIZES`]; `response_format` is `b64_json` (default) or `url` — brain has no
/// object store, so a `url` request is still answered with `b64_json` (documented);
/// any other value is a 400. `quality`/`style`/`background` etc. are accepted and
/// ignored. An optional `seed` (non-standard, honoured when present) seeds
/// generation; an optional `precision` (non-standard, `"int8"`|`"fp32"`) selects
/// the DiT precision on a model that supports it (zimage) — omitted, the
/// resident model's own default applies.
fn parse_image_request(provider: Provider, body: &Value) -> Result<ImageRequest, ApiError> {
    let prompt = body
        .get("prompt")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::invalid_request(provider, "'prompt' is required"))?
        .to_string();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::invalid_request(provider, "'model' is required"))?
        .to_string();

    let n = match body.get("n") {
        None | Some(Value::Null) => 1,
        Some(v) => {
            let n = v.as_i64().filter(|&n| (1..=10).contains(&n)).ok_or_else(|| ApiError::invalid_request(provider, "'n' must be an integer between 1 and 10"))?;
            n as u32
        }
    };

    let size_label = match body.get("size") {
        None | Some(Value::Null) => "1024x1024".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err(ApiError::invalid_request(provider, "'size' must be a string like \"1024x1024\"")),
    };
    let (width, height) = IMAGE_SIZES
        .iter()
        .find(|(label, ..)| *label == size_label)
        .map(|(_, w, h)| (*w, *h))
        .ok_or_else(|| {
            let allowed = IMAGE_SIZES.iter().map(|(l, ..)| *l).collect::<Vec<_>>().join(", ");
            ApiError::invalid_request(provider, format!("unsupported 'size' {size_label:?}; allowed: {allowed}"))
        })?;

    // response_format: accept both, but always answer with b64_json (no object store
    // for a hosted URL). An unknown value is a 400.
    match body.get("response_format") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s == "b64_json" || s == "url" => {}
        Some(_) => return Err(ApiError::invalid_request(provider, "'response_format' must be \"b64_json\" or \"url\"")),
    }

    // precision: same shape as response_format above -- an unrecognized value is
    // a 400, not a silent fall-through to whatever the model defaults to.
    let precision = match body.get("precision") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s == "int8" || s == "fp32" => Some(s.clone()),
        Some(_) => return Err(ApiError::invalid_request(provider, "'precision' must be \"int8\" or \"fp32\"")),
    };

    let seed = match body.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_i64().ok_or_else(|| ApiError::invalid_request(provider, "'seed' must be an integer"))?),
    };
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    Ok(ImageRequest { model, prompt, n, width, height, size_label, seed, stream, precision })
}

/// The image-action [`Invocation`] for the `i`-th requested image: prompt + size,
/// and with a requested seed a per-image one (`seed + i`, so `n>1` yields
/// distinct but reproducible images). Without one, every image's action draws
/// its own random seed.
fn image_invocation(req: &ImageRequest, i: u32) -> Invocation {
    let mut inv = Invocation::new()
        .set("prompt", json!(req.prompt))
        .set("width", json!(req.width))
        .set("height", json!(req.height));
    if let Some(seed) = req.seed {
        inv = inv.set("seed", json!(seed.wrapping_add(i as i64)));
    }
    if let Some(p) = &req.precision {
        inv = inv.set("precision", json!(p));
    }
    inv
}

/// Read the generated image from an [`capability::Outcome`] and return it as
/// base64-of-PNG (OpenAI's `b64_json`). The blob is either already a PNG (base64 it
/// as-is) or brain's raw HWC-f32 image wire format (`{w,h,c}` meta, f32-LE in
/// `[0,1]`), which is quantised to 8-bit RGB and PNG-encoded via [`crate::png`].
fn image_b64_from_outcome(o: &capability::Outcome) -> Result<String, String> {
    let blob = o.blobs.get("image").ok_or("model returned no 'image' output blob")?;
    if blob.bytes.starts_with(&png::SIGNATURE) {
        return Ok(events::base64::encode(&blob.bytes));
    }
    // Raw HWC f32 in [0,1] (capability::blob::image_blob): quantise to RGB8.
    let dim = |k: &str| blob.meta.get(k).and_then(|v| v.as_u64());
    let (w, h) = (dim("w").ok_or("image blob missing 'w'")? as u32, dim("h").ok_or("image blob missing 'h'")? as u32);
    let px = w as usize * h as usize;
    if px == 0 || blob.bytes.len() % 4 != 0 {
        return Err("image blob is not a whole number of f32 samples".into());
    }
    let samples: Vec<f32> = blob.bytes.as_chunks::<4>().0.iter().map(|q| f32::from_le_bytes([q[0], q[1], q[2], q[3]])).collect();
    if !samples.len().is_multiple_of(px) {
        return Err(format!("image blob ({} samples) is not a whole number of {w}×{h} planes", samples.len()));
    }
    let c = samples.len() / px;
    let q = |f: f32| (f.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut rgb = Vec::with_capacity(px * 3);
    for i in 0..px {
        let s = &samples[i * c..i * c + c];
        match c {
            1 => rgb.extend_from_slice(&[q(s[0]), q(s[0]), q(s[0])]), // grayscale → RGB
            _ => rgb.extend_from_slice(&[q(s[0]), q(s[1]), q(s[2])]), // RGB (drop alpha if c==4)
        }
    }
    Ok(events::base64::encode(&png::encode_rgb8(&rgb, w, h)))
}

/// The image handler shared by the OpenAI and OpenRouter surfaces (identical
/// `CreateImageRequest`/`ImagesResponse` grammar; the provider only shapes errors).
/// Non-streaming: dispatch the resolved text-to-image action once per requested image
/// through [`bridge::submit`] (so admission → 429 is enforced as for chat), collect
/// one `b64_json` PNG per image. Streaming (`stream:true`): map the denoise-step
/// progress to OpenAI image streaming events (see [`stream_images`]).
pub async fn handle_images(state: AppState, body: Bytes) -> Response {
    let provider = state.provider;
    let body: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return ApiError::invalid_request(provider, format!("invalid JSON body: {e}")).into_response(),
    };
    let mut req = match parse_image_request(provider, &body) {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    // Resolve the model → the text-to-image action to dispatch (404 if unknown/non-image).
    // On the OpenRouter surface this also strips a `"<provider>/"` prefix and walks a
    // `models` fallback array; OpenAI is exact-match only. The resolved local id
    // replaces the requested one for dispatch.
    let manifests = state.exec.manifests(); // one catalog snapshot per request (see catalog::resolve_chat)
    let action = match catalog::resolve_model(provider, &body, |id| catalog::resolve_image(&manifests, id)) {
        Some((id, action)) => {
            req.model = id;
            action
        }
        None => {
            let requested = req.model.clone();
            match bridge::ensure_and_recheck(&state, provider, &requested, |id| catalog::resolve_image(&state.exec.manifests(), id)).await {
                Ok(action) => action,
                Err(e) => return e.into_response(),
            }
        }
    };

    // A size the model does not draw is the client's to fix, not something
    // to queue behind the model's load.
    if let Err(e) = catalog::image_size_fits(&state.exec.manifests(), &req.model, &action, req.width, req.height) {
        return ApiError::invalid_request(provider, format!("unsupported 'size' {:?}: {e}", req.size_label)).into_response();
    }
    if req.stream {
        return stream_images(state, req, action).await;
    }
    // Each image's call is held to the model's own action before any is queued, as `/v1/run` holds every call.
    let calls = match (0..req.n).map(|i| bridge::admit(&state, &req.model, &action, image_invocation(&req, i), bridge::Naming::Params)).collect::<Result<Vec<_>, _>>() {
        Ok(calls) => calls,
        Err(e) => return e.into_response(),
    };

    // The `n` images are submitted together (order preserved by position), so
    // a model that draws several at once receives them as one batch; awaiting
    // them one at a time would hand it one image per dispatch. Admission is
    // still enforced per job by `bridge::submit`, and the first failure drops
    // the rest, keeping the request all-or-nothing.
    let outcomes = match futures::future::try_join_all(calls.into_iter().map(|call| bridge::submit(&state, call))).await {
        Ok(o) => o,
        Err(e) => return e.into_response(),
    };
    let mut data: Vec<Value> = Vec::with_capacity(req.n as usize);
    for outcome in &outcomes {
        match image_b64_from_outcome(outcome) {
            Ok(b64) => data.push(json!({ "b64_json": b64 })),
            Err(e) => return ApiError::invalid_request(provider, e).into_response(),
        }
    }
    Json(json!({ "created": now_unix(), "data": data })).into_response()
}

/// The `size` value the streaming events may carry: the request size if it is in the
/// stream schema's enum, else `"auto"` (arbitrary sizes are not a valid stream enum).
fn stream_size(label: &str) -> &'static str {
    if STREAM_SIZES.contains(&label) {
        // Return a 'static copy from the whitelist (the event schema constrains this).
        STREAM_SIZES.iter().copied().find(|s| *s == label).unwrap()
    } else {
        "auto"
    }
}

/// One `image_generation.partial_image` event (progress tick, no true pixels — brain
/// does not expose intermediate denoise latents, so `b64_json` is empty).
fn partial_event(size: &str, index: u32) -> Value {
    json!({
        "type": "image_generation.partial_image",
        "b64_json": "",
        "created_at": now_unix(),
        "size": size,
        "quality": "auto",
        "background": "auto",
        "output_format": "png",
        "partial_image_index": index,
    })
}

/// The terminal `image_generation.completed` event carrying the final PNG `b64_json`.
fn completed_event(size: &str, b64: &str) -> Value {
    json!({
        "type": "image_generation.completed",
        "b64_json": b64,
        "created_at": now_unix(),
        "size": size,
        "quality": "auto",
        "background": "auto",
        "output_format": "png",
        // brain does not meter image tokens; report a zeroed usage (schema-required).
        "usage": {
            "total_tokens": 0, "input_tokens": 0, "output_tokens": 0,
            "input_tokens_details": { "text_tokens": 0, "image_tokens": 0 },
        },
    })
}

/// The SSE image stream: run the admission race FIRST (a shed request is a plain 429,
/// not an event-stream), then map each denoise-step progress tick to an
/// `image_generation.partial_image` event and the final image to a terminal
/// `image_generation.completed` event. Only the first image (`n` is effectively 1 for
/// the streaming surface) is streamed. Partial events carry no pixels (brain exposes
/// no intermediate latents); the completed event carries the real PNG.
async fn stream_images(state: AppState, req: ImageRequest, action: String) -> Response {
    use futures::StreamExt;
    let provider = state.provider;
    let call = match bridge::admit(&state, &req.model, &action, image_invocation(&req, 0), bridge::Naming::Params) {
        Ok(call) => call,
        Err(e) => return e.into_response(),
    };
    let mut src = match bridge::stream_progress(&state, call).await {
        Ok(src) => src,
        Err(e) => return e.into_response(),
    };
    let size = stream_size(&req.size_label).to_string();
    let events = async_stream::stream! {
        let mut idx = 0u32;
        while let Some(msg) = src.next().await {
            match msg {
                StreamMsg::Progress(..) => {
                    yield Ok::<Event, Infallible>(Event::default().data(partial_event(&size, idx).to_string()));
                    idx += 1;
                }
                StreamMsg::Fetching(p) => {
                    yield Ok(Event::default().comment(p.comment_text()));
                }
                StreamMsg::Delta(_) | StreamMsg::Event(_) => {} // image generation has no text/chat-event deltas
                StreamMsg::Done(outcome) => match image_b64_from_outcome(&outcome) {
                    Ok(b64) => yield Ok(Event::default().data(completed_event(&size, &b64).to_string())),
                    Err(e) => yield Ok(Event::default().data(ApiError::invalid_request(provider, e).body().to_string())),
                },
                StreamMsg::Err(e) => {
                    yield Ok(Event::default().data(e.body().to_string()));
                    return;
                }
            }
        }
    };
    Sse::new(events.boxed()).keep_alive(KeepAlive::default()).into_response()
}

/// The SSE `chat.completion.chunk` stream: a role chunk, one content chunk per token
/// delta, a terminal chunk carrying `finish_reason`, an optional usage-only chunk
/// (when `stream_options.include_usage`), then `data: [DONE]`.
fn render_chat_stream(mut src: bridge::EventStream, model: String, native: bool, want_usage: bool) -> Response {
    use futures::StreamExt;
    let id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let events = async_stream::stream! {
        // The role chunk announces an assistant message, and it is emitted
        // LAZILY - only once this request has actually produced something to
        // put in one.
        //
        // Emitting it up front is what let a failed request read as a
        // successful empty one: a request that died inside the model (a lane
        // panic - a real 30B load OOM'd a card exactly this way) still sent a
        // syntactically valid `{"role":"assistant","content":""}` chunk before
        // the error, and a client that accumulates `choices` and stops at
        // `[DONE]` reported success with empty text. With nothing emitted
        // before the failure, such a stream now carries NO assistant-message
        // frame at all - only the named `error` event - so there is no empty
        // success left to mistake it for.
        let mut announced = false;
        macro_rules! announce {
            () => {
                if !announced {
                    announced = true;
                    yield Ok::<Event, Infallible>(Event::default().data(chunk(&id, &model, json!({ "role": "assistant", "content": "" }), None, native).to_string()));
                }
            };
        }

        let mut finish = String::from("stop");
        let (mut prompt, mut completion, mut reasoning, mut cached) = (0i64, 0i64, 0i64, None);
        // Whether any real token delta was streamed. A model that only reports
        // coarse `Progress::step` ticks (no `delta`) - `brain/qwen3omnimoe` is one -
        // produces its whole answer in the terminal `Outcome` and would
        // otherwise stream a syntactically valid but EMPTY assistant message.
        // See the `Done` arm below for the one-shot fallback chunk.
        let mut saw_delta = false;
        // The terminal outcome's full text, emitted as a single content chunk
        // only when nothing was streamed incrementally.
        let mut final_text = String::new();
        let mut served = None;
        let mut fingerprint = None;
        let mut captured = None;
        let mut sampled = None;
        while let Some(msg) = src.next().await {
            match msg {
                StreamMsg::Delta(piece) => {
                    saw_delta = true;
                    announce!();
                    yield Ok(Event::default().data(chunk(&id, &model, json!({ "content": piece }), None, native).to_string()));
                }
                StreamMsg::Event(v) => {
                    // reasoning_content / tool_calls deltas only — never delta.content
                    // (see `event_delta`'s doc comment).
                    if let Some(delta) = event_delta(&v) {
                        announce!();
                        yield Ok(Event::default().data(chunk(&id, &model, delta, None, native).to_string()));
                    }
                }
                StreamMsg::Progress(..) => {} // chat streams token deltas, not coarse steps
                StreamMsg::Fetching(p) => {
                    yield Ok(Event::default().comment(p.comment_text()));
                }
                StreamMsg::Done(outcome) => {
                    announce!();
                    let co = bridge::read_chat_outcome(&outcome);
                    served = co.served();
                    fingerprint = co.system_fingerprint();
                    sampled = co.sampled.clone();
                    let mut capture = json!({ "choices": [{}] });
                    attach_token_capture(&mut capture, &co);
                    captured = Some(capture);
                    prompt = co.prompt_tokens;
                    completion = co.completion_tokens;
                    reasoning = co.reasoning_tokens;
                    cached = co.cached_tokens;
                    finish = co.finish;
                    final_text = co.text;
                }
                StreamMsg::Err(e) => {
                    // Surface the error as a NAMED `error` SSE event (mirrors the
                    // Anthropic surface, see `anthropic.rs`'s `StreamMsg::Err` arm),
                    // then terminate. The payload itself stays a bare `{"error":
                    // ...}` object - real OpenAI does the same for a mid-stream
                    // failure, and there is no `finish_reason` value in the actual
                    // OpenAI schema that means "error" (`stop`/`length`/
                    // `tool_calls`/`content_filter`/`function_call` only - see
                    // `tests/specs/openai.json`'s `CreateChatCompletionStreamResponse`),
                    // so forcing this into a normal chunk shape would just be a
                    // different lie. `event("error")` is the addition: it was
                    // previously unnamed, so a client that dispatches on SSE event
                    // name (rather than inspecting every `data:` payload) had no
                    // signal to key off at all.
                    yield Ok(Event::default().event("error").data(e.body().to_string()));
                    yield Ok(Event::default().data("[DONE]"));
                    return;
                }
            }
        }
        // Fallback for a resident that never emitted a token delta: stream the
        // completed outcome's text as ONE content chunk so the assistant message
        // isn't empty. Invisible to residents that DO stream (`saw_delta`).
        if !saw_delta && !final_text.is_empty() {
            yield Ok(Event::default().data(chunk(&id, &model, json!({ "content": final_text }), None, native).to_string()));
        }

        // A stream that reached its terminal outcome always carries an
        // assistant message, even an empty one - that IS a successful empty
        // answer, and is what distinguishes it from the failure path above.
        if !announced {
            yield Ok(Event::default().data(chunk(&id, &model, json!({ "role": "assistant", "content": "" }), None, native).to_string()));
        }
        // Terminal chunk: finish_reason, and the answer's `sampled` blob as the last part of the message's delta.
        let delta = sampled.map_or_else(|| json!({}), |sampled| json!({ "sampled": sampled }));
        let mut last = chunk(&id, &model, delta, Some(&finish), native);
        if let Some(fingerprint) = fingerprint {
            last["system_fingerprint"] = json!(fingerprint);
        }
        if let Some(served) = served {
            last["brain"] = served;
        }
        if let Some(capture) = captured {
            for key in ["prompt_token_ids", "policy_trace"] {
                if let Some(v) = capture.get(key) {
                    last[key] = v.clone();
                }
            }
            for key in ["token_ids", "logprobs"] {
                if let Some(v) = capture["choices"][0].get(key) {
                    last["choices"][0][key] = v.clone();
                }
            }
        }
        yield Ok(Event::default().data(last.to_string()));

        if want_usage {
            let usage_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": CREATED_UNIX,
                "model": model,
                "choices": [],
                "usage": usage(prompt, completion, reasoning, cached),
            });
            yield Ok(Event::default().data(usage_chunk.to_string()));
        }
        yield Ok(Event::default().data("[DONE]"));
    };
    Sse::new(events.boxed()).keep_alive(KeepAlive::default()).into_response()
}

#[cfg(test)]
mod tests {

    #[test]
    fn unknown_template_kwargs_are_handed_on_and_known_ones_are_not_doubled() {
        let msg = json!([{"role": "user", "content": "hi"}]);
        let inv = to_invocation(Provider::OpenAI, &json!({"model": "m", "messages": msg, "chat_template_kwargs": {"clear_thinking": true, "enable_thinking": false}})).unwrap().1;
        assert_eq!(inv.get_str("chat_template_kwargs").as_deref(), Some(r#"{"clear_thinking":true}"#));
        assert_eq!(inv.get_bool("enable_thinking"), Some(false));
        let inv = to_invocation(Provider::OpenAI, &json!({"model": "m", "messages": msg, "chat_template_kwargs": {"enable_thinking": false}})).unwrap().1;
        assert_eq!(inv.get_str("chat_template_kwargs"), None);
    }

    /// A tool schema reaches the model's template with its members in the order the client wrote them.
    #[test]
    fn tools_reach_the_invocation_as_the_client_wrote_them() {
        let raw = br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"integer"}},"required":["z"]}}}]}"#;
        let body: Value = serde_json::from_slice(raw).unwrap();
        let (_, inv, _) = to_invocation(Provider::OpenAI, &body).unwrap();
        assert!(inv.get_str("tools").unwrap().find("\"function\"").unwrap() < inv.get_str("tools").unwrap().find("\"type\"").unwrap(), "the parsed value sorts its members");
        let inv = with_tools_as_written(raw, inv);
        let tools = inv.get_str("tools").unwrap();
        assert!(tools.starts_with(r#"[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"z":"#), "{tools}");
        // Without tools, or with a body that is not the tools array, the invocation is untouched.
        let (_, plain, _) = to_invocation(Provider::OpenAI, &json!({"model":"m","messages":[{"role":"user","content":"hi"}]})).unwrap();
        assert!(with_tools_as_written(br#"{"model":"m"}"#, plain).get_str("tools").is_none());
    }

    #[test]
    fn max_tiles_reaches_the_invocation_from_either_extension_point_and_is_bounded() {
        let msg = json!([{"role": "user", "content": "read"}]);
        let top = to_invocation(Provider::OpenAI, &json!({"model": "m", "messages": msg, "max_tiles": 0})).unwrap().1;
        assert_eq!(top.get_i64("max_tiles"), Some(0));
        let nested = to_invocation(Provider::OpenAI, &json!({"model": "m", "messages": msg, "chat_template_kwargs": {"max_tiles": 4}})).unwrap().1;
        assert_eq!(nested.get_i64("max_tiles"), Some(4));
        let unset = to_invocation(Provider::OpenAI, &json!({"model": "m", "messages": msg})).unwrap().1;
        assert_eq!(unset.get_i64("max_tiles"), None, "unset stays the model's own default");
        for bad in [json!(-1), json!(65), json!("many"), json!(2.5)] {
            let e = to_invocation(Provider::OpenAI, &json!({"model": "m", "messages": msg, "max_tiles": bad})).unwrap_err();
            assert!(format!("{e:?}").contains("max_tiles"), "{bad}: {e:?}");
        }
    }
    /// A chat request without `max_tokens` puts no budget on the reply: the
    /// engine runs it to its end of turn or the end of the context. Either
    /// name, when sent, is the budget.
    #[test]
    fn an_omitted_max_tokens_leaves_the_chat_reply_unbounded() {
        let msg = json!([{"role": "user", "content": "hi"}]);
        let unset = to_invocation(Provider::OpenAI, &json!({"model": "m", "messages": msg})).unwrap().1;
        assert_eq!(unset.get_i64("max_new"), None);
        for name in ["max_tokens", "max_completion_tokens"] {
            let set = to_invocation(Provider::OpenAI, &json!({"model": "m", "messages": msg, name: 77})).unwrap().1;
            assert_eq!(set.get_i64("max_new"), Some(77), "{name}");
        }
    }
    /// OpenAI's `completion_tokens_details.reasoning_tokens` appears only when the reply spent tokens thinking.
    #[test]
    fn usage_reports_reasoning_tokens_only_when_there_were_some() {
        assert!(usage(10, 5, 0, None).get("completion_tokens_details").is_none());
        let u = usage(10, 5, 3, None);
        assert_eq!(u["completion_tokens_details"]["reasoning_tokens"], 3);
        assert_eq!((u["prompt_tokens"].as_i64(), u["completion_tokens"].as_i64(), u["total_tokens"].as_i64()), (Some(10), Some(5), Some(15)));
    }

    use super::*;

    /// One embeddings request embeds a bounded number of strings.
    #[test]
    fn an_embeddings_request_carries_a_bounded_number_of_inputs() {
        let at = |n: usize| json!({"model": "m", "input": vec!["a"; n]});
        assert!(parse_embedding_request(Provider::OpenAI, &at(MAX_EMBEDDING_INPUTS)).is_ok());
        let err = parse_embedding_request(Provider::OpenAI, &at(MAX_EMBEDDING_INPUTS + 1)).err().expect("refused");
        assert!(err.message.contains("at most"), "{}", err.message);
    }

    /// A query embedding names its task instruction and every input is bounded in tokens: both reach the
    /// `embed` call, and a malformed one is refused by name before any job exists.
    #[test]
    fn an_embeddings_request_may_carry_an_instruction_and_a_token_bound() {
        let req = parse_embedding_request(
            Provider::OpenAI,
            &json!({"model": "m", "input": ["a"], "instruction": "find letters", "max_tokens": 512}),
        )
        .unwrap();
        let call = embed_invocation(&req, "a");
        assert_eq!(call.params["instruction"], json!("find letters"));
        assert_eq!(call.params["max_tokens"], json!(512));
        let plain = embed_invocation(&parse_embedding_request(Provider::OpenAI, &json!({"model": "m", "input": "a"})).unwrap(), "a");
        assert!(plain.params.get("instruction").is_none() && plain.params.get("max_tokens").is_none());
        for bad in [json!({"instruction": ""}), json!({"instruction": 3}), json!({"max_tokens": -1}), json!({"max_tokens": "x"})] {
            let mut body = json!({"model": "m", "input": ["a"]});
            body.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
            assert!(parse_embedding_request(Provider::OpenAI, &body).is_err(), "{body}");
        }
    }

    /// An unseeded image request leaves the seed to each image's action (a
    /// fresh random one); a seeded one gives image `i` the seed `seed + i`.
    #[test]
    fn an_image_seed_is_forwarded_only_when_requested() {
        let unseeded = parse_image_request(Provider::OpenAI, &json!({"model": "m", "prompt": "p", "n": 2})).unwrap();
        assert_eq!(image_invocation(&unseeded, 1).get_i64("seed"), None);
        let seeded = parse_image_request(Provider::OpenAI, &json!({"model": "m", "prompt": "p", "n": 2, "seed": 5})).unwrap();
        assert_eq!((image_invocation(&seeded, 0).get_i64("seed"), image_invocation(&seeded, 1).get_i64("seed")), (Some(5), Some(6)));
        assert!(parse_image_request(Provider::OpenAI, &json!({"model": "m", "prompt": "p", "seed": "x"})).is_err());
    }
}
