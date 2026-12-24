// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The ONE resident glue between a residency [`Instance`] and the generic
//! continuous-batching scheduler, `model::serve::Scheduler<D: PagedDecoder>`.
//! A crate of its own because both the catalog's residents and a model crate's
//! multi-device resident (qwen35's released GGUF) build on it.
//!
//! Every text LLM brain serves - Qwen3, Qwen3.8 (fp32 and the quantized
//! released checkpoint), Qwen3.5-MoE - hands its decoder to a `Scheduler` and
//! drives it through [`run_batch_scheduled`]. The scheduler owns admission,
//! per-sequence sampling streams (a request's seed reproduces its tokens
//! whatever else shares the batch), stop ids and preemption; a decode
//! iteration carries one row per running sequence in a single batched
//! forward. What differs between model families is only how a request becomes
//! a prompt, and which adapter (if any) it runs under; that is the
//! [`Frontend`] seam, so no family needs its own copy of the drive loop.
//!
//! Scope of "continuous": sequences join and leave the batch between steps
//! and between prefills, for everything handed to ONE `run_batch` call (the
//! dispatcher groups queued jobs into such a call). `run_batch` takes only
//! what it was given, so work arriving during that call waits for the next
//! one; `run_open_scheduled` instead keeps taking jobs from its feed and
//! admits the ones that arrive while the group runs.

pub mod adapter_registry;
pub mod adapter_release;
pub mod image_frontend;
pub mod version_retention;
pub mod weight_versions;
mod count;
mod resident;
mod routing;
mod score;
pub use count::{count_tokens_batch, with_token_count, COUNT_TOKENS_ACTION};
pub use resident::{frontend_params, generate_spec};
pub use routing::request_prefix_chain;
pub use score::{score_batch_scheduled, score_spec, MAX_ANSWERS_PER_CALL, MAX_ANSWERS_PER_RECORD, MAX_SCORE_RECORDS, SCORE_ACTION};

use capability::{ActionResult, ActionSpec, Invocation, ParamSpec, ParamType, Progress};
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use model::serve::{PagedDecoder, PromptEmbeds, RejectReason, Request, Scheduler, Submission};
pub use qwen3::chat::ParsedRequest;
use qwen3::chat::SeqState;
use residency::{AdapterIdentity, Instance, JobFeed};

/// Where a request being built in the background delivers its result.
pub type Encoding = std::sync::mpsc::Receiver<Result<(ParsedRequest, Option<PromptEmbeds>), String>>;

/// How one model family turns a request into a prompt and names its failures.
pub trait Frontend {
    /// The tokenizer prompts are built with and generated ids decode through.
    fn tok(&self) -> &QwenBpe;
    /// The ids that end a generation.
    fn stop(&self) -> &[u32];
    /// A short family label for logs and scheduler rejections.
    fn label(&self) -> &str;
    /// Render and tokenize `inv`.
    fn parse(&self, inv: &Invocation) -> Result<ParsedRequest, String>;
    /// [`Self::parse`] for a family whose prompts carry embedding rows from an
    /// encoder (a vision tower): the request and the rows that stand at some of
    /// its positions. The default has no rows, so a text family implements only
    /// [`Self::parse`]; a family with rows implements this one (and `parse` as its
    /// request half).
    fn parse_embedded(&self, inv: &Invocation) -> Result<(ParsedRequest, Option<PromptEmbeds>), String> {
        self.parse(inv).map(|req| (req, None))
    }
    /// Whether building a request runs an encoder over its inputs. Such a request is
    /// not screened ahead of its slot (that would run the encoder twice); admission
    /// still refuses one that can never run, with the same message.
    fn encodes_inputs(&self) -> bool {
        false
    }
    /// Start building `inv`'s request on a background worker and hand back where its result will
    /// arrive, so the scheduler keeps decoding other requests meanwhile; `None` builds it inline
    /// ([`Self::parse_embedded`]). A family whose encoder runs on its own device or stream
    /// answers with the encoder's queue: the request is admitted to the scheduler the moment its
    /// rows exist, and an encode overlaps decode instead of stalling it.
    fn parse_in_background(&self, _inv: &Invocation) -> Option<Encoding> {
        None
    }
    /// The adapter `inv` runs under; `None` is the base model.
    fn route(&self, _inv: &Invocation) -> Result<Option<(model::serve::AdapterId, AdapterIdentity)>, String> {
        Ok(None)
    }
    /// The release of the whole weights this front end serves, when it serves a published version of them
    /// ([`crate::weight_versions`]): named by every reply no adapter's identity names. `None` for a base, which
    /// names no release.
    fn release(&self) -> Option<AdapterIdentity> {
        None
    }
    /// Whether what [`Self::route`] answers from is out of date, so a request
    /// routed now could run on a release that has since been replaced. An open
    /// group refreshes before it admits a request while this is `true`
    /// ([`run_open_scheduled`]), running or not.
    fn stale(&self) -> bool {
        false
    }
    /// `sha256:<hex>` of the base checkpoint this front end serves, once it is
    /// known (hashing a multi-gigabyte file takes a while and does not hold
    /// requests up). `None` until then, or when the front end does not know it.
    fn base_digest(&self) -> Option<String> {
        None
    }
    /// `sha256:<hex>` of the tokenizer file this front end encodes with, when it was read from one: which vocabulary and
    /// merges the token ids of a policy trace belong to.
    fn tokenizer_digest(&self) -> Option<String> {
        self.tok().digest().map(str::to_string)
    }
    /// `sha256:<hex>` of the token ids this front end renders for a fixed probe conversation (system, user, assistant,
    /// user, and one tool definition): the identity of the whole prompt path, template and tokenizer together, by what
    /// it does and not by a file name. Two front ends that render a conversation differently cannot share it, so a
    /// trainer that holds a trace's digest against its own can tell a changed template from a changed model. `None`
    /// when the front end cannot render the probe.
    fn chat_template_digest(&self) -> Option<String> {
        use sha2::{Digest as _, Sha256};
        const MESSAGES: &str = r#"[{"role":"system","content":"probe system"},{"role":"user","content":"probe question"},{"role":"assistant","content":"probe answer"},{"role":"user","content":"probe follow-up"}]"#;
        const TOOLS: &str = r#"[{"type":"function","function":{"name":"probe_tool","description":"a probe","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}}]"#;
        let probe = Invocation::new().set("messages", serde_json::json!(MESSAGES));
        let ids = self.parse(&probe.clone().set("tools", serde_json::json!(TOOLS))).or_else(|_| self.parse(&probe)).ok()?.ids;
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        Some(format!("sha256:{}", hex::encode(Sha256::digest(&bytes))))
    }
    /// The caller-facing message for a request the scheduler refused.
    fn rejection(&self, _inv: &Invocation, reason: &RejectReason) -> String {
        match reason {
            // A full card is a condition the caller can act on (retry later, shorten the prompt), so it carries a
            // retryable class: the scheduler reaches here only for a request that failed alone on the card.
            RejectReason::DeviceOutOfMemory { .. } => capability::failure::tag(capability::failure::FailureClass::Unavailable, format!("{}: {reason}", self.label())),
            _ => format!("{}: {reason}", self.label()),
        }
    }
}

/// A shared front end is a front end: an instance that is rebuilt (a demoted one promoted again) keeps its tokenizer
/// by sharing it.
impl<F: Frontend + ?Sized> Frontend for std::sync::Arc<F> {
    fn tok(&self) -> &QwenBpe {
        (**self).tok()
    }
    fn stop(&self) -> &[u32] {
        (**self).stop()
    }
    fn label(&self) -> &str {
        (**self).label()
    }
    fn parse(&self, inv: &Invocation) -> Result<ParsedRequest, String> {
        (**self).parse(inv)
    }
    fn parse_embedded(&self, inv: &Invocation) -> Result<(ParsedRequest, Option<PromptEmbeds>), String> {
        (**self).parse_embedded(inv)
    }
    fn parse_in_background(&self, inv: &Invocation) -> Option<Encoding> {
        (**self).parse_in_background(inv)
    }
    fn encodes_inputs(&self) -> bool {
        (**self).encodes_inputs()
    }
    fn route(&self, inv: &Invocation) -> Result<Option<(model::serve::AdapterId, AdapterIdentity)>, String> {
        (**self).route(inv)
    }
    fn release(&self) -> Option<AdapterIdentity> {
        (**self).release()
    }
    fn stale(&self) -> bool {
        (**self).stale()
    }
    fn base_digest(&self) -> Option<String> {
        (**self).base_digest()
    }
    fn tokenizer_digest(&self) -> Option<String> {
        (**self).tokenizer_digest()
    }
    fn chat_template_digest(&self) -> Option<String> {
        (**self).chat_template_digest()
    }
    fn rejection(&self, inv: &Invocation, reason: &RejectReason) -> String {
        (**self).rejection(inv, reason)
    }
}

/// One request in a [`Group`]: its parsed streaming state and the scheduler id
/// it runs under.
struct Job {
    invocation: Invocation,
    /// `None` once the job has its result (or never had a scheduled request).
    seq: Option<SeqState>,
    id: Option<u64>,
    /// The release the request's adapter was routed to; a reply names it.
    identity: Option<AdapterIdentity>,
    /// What the request asked to get back about the tokens it was decoded
    /// from, and the prompt ids to return when it asked for them.
    capture: Capture,
    /// The base checkpoint's digest when the request was admitted, if known.
    base_digest: Option<String>,
    /// The adapter the request runs under, which a policy trace is scored in.
    adapter: Option<model::serve::AdapterId>,
    /// The sampler settings the scheduler was handed for the request, which it draws with unchanged; the reply echoes
    /// them ([`sampler_settings`]). `None` until the request is submitted.
    sample: Option<model::serve::SampleParams>,
    /// The chat prompt the answer is generated after, which the reply's `sampled` blob names; `None` for a raw
    /// prompt and until the request is submitted.
    replay: Option<ReplayContext>,
}

/// What a chat reply's `sampled` blob says of its prompt ([`data::replay::Sampled`]), and the prompt's history.
struct ReplayContext {
    prefill: Vec<u32>,
    context_len: usize,
    context_hash: String,
    history: serde_json::Value,
}

impl Job {
    /// A job slot that holds nothing: numbering filler, and the stand-in while a job's request is being submitted.
    fn placeholder() -> Job {
        Job { invocation: Invocation::new(), seq: None, id: None, identity: None, capture: Capture::default(), base_digest: None, adapter: None, sample: None, replay: None }
    }
}

/// The token-level facts a request asks to have returned (`logprobs`,
/// `return_token_ids`): off unless set, so a request pays only for what it
/// reads.
#[derive(Default)]
struct Capture {
    logprobs: bool,
    token_ids: bool,
    /// `return_raw`: also return the generated text exactly as decoded (see [`Capture::attach`]).
    raw: bool,
    /// `policy_trace`: the temperature the full-distribution log-probabilities are taken at (see [`PolicyTrace`]).
    trace: Option<f32>,
    /// `policy_trace_top_log_probs`: how many of the most probable tokens of each generated position's row the trace
    /// carries besides the sampled token's figure (`0`: none).
    top: usize,
    /// `policy_trace_support`: the most survivors of a cut draw the trace reports as each token's support (`0`: none).
    support: usize,
    prompt: Vec<u32>,
}

/// The `generate` param a request's answer format travels in: the OpenAI `response_format` object as JSON text.
pub const RESPONSE_FORMAT_PARAM: &str = "response_format";

/// `spec` declaring that its answers can be held to a format ([`answer_constraint`]): the `response_format` param. Only a
/// resident whose requests run through this crate's scheduler loop ([`run_batch_scheduled`], [`run_open_scheduled`]) on a
/// decoder that reads its rows back declares it, so a model card's `structured_output` is true exactly where it holds.
pub fn with_answer_constraints(spec: ActionSpec) -> ActionSpec {
    spec.param(ParamSpec::new(
        RESPONSE_FORMAT_PARAM,
        ParamType::Str,
        "the answer's format, as OpenAI's response_format object in JSON text: {\"type\":\"json_object\"} or {\"type\":\"json_schema\",\"json_schema\":{\"schema\":...}} (a bounded JSON Schema subset); every token is drawn among those that keep the answer valid, so an answer that ends parses and validates",
    ))
}

/// The format a request's answer is held to, when it asks for one: its `response_format`, or a forced tool call
/// (`tool_choice` `required` or a named function) on a chat format whose calls are `<tool_call>` JSON or typed tool-call
/// messages. `stop` are the ids that end the sequence, allowed exactly once the answer is whole. A reply whose prompt
/// opens a think block thinks freely first and answers in the format after the block closes; a typed-message reply
/// answers at once in one text (or tool-call) message, writing no reasoning message before it. A request the format cannot hold to
/// (`ignore_eos`, stop strings, both a format and a forced call) is refused.
pub fn answer_constraint(inv: &Invocation, req: &ParsedRequest, tok: &QwenBpe, stop: &[u32]) -> Result<Option<data::json_constraint::Constraint>, String> {
    use capability::failure::{tag, FailureClass};
    use data::json_constraint::Grammar;
    let refuse = |why: String| tag(FailureClass::InvalidRequest, why);
    let format = match inv.get_str(RESPONSE_FORMAT_PARAM) {
        Some(text) => {
            let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| refuse(format!("response_format: not JSON: {e}")))?;
            Grammar::compile(&value).map_err(refuse)?
        }
        None => None,
    };
    let call = forced_call(inv, req, tok).map_err(refuse)?;
    let grammar = match (format, call) {
        (None, None) => return Ok(None),
        (Some(_), Some(_)) => return Err(refuse("response_format and a forced tool_choice ask for two different answers; send one".to_string())),
        // A typed-message reply is a run of messages: the answer is one text message.
        (Some(g), None) if req.flavor == data::qwen_chat::TemplateFlavor::TypedMessages && !req.raw => {
            use data::message_scan::{CONTENT_TEXT, END_MESSAGE};
            g.enclosed(marker(tok, CONTENT_TEXT), marker(tok, END_MESSAGE)).map_err(refuse)?
        }
        (Some(g), None) | (None, Some(g)) => g,
    };
    // A prompt that opens a think block is answered after it: the thought is free text up to its closing tag.
    let grammar = match (req.thinking_open, tok.special_id("</think>")) {
        (false, _) => grammar,
        (true, Some(close)) => grammar.after_free_text(close),
        (true, None) => return Err(refuse("this prompt opens a think block that the vocabulary has no closing token for, so a constrained answer cannot follow it: send enable_thinking false".to_string())),
    };
    if stop.is_empty() || inv.get_bool("ignore_eos").unwrap_or(false) {
        return Err(refuse("response_format and a forced tool_choice end the reply at the end of the answer, which ignore_eos forbids".to_string()));
    }
    if !req.stops.is_empty() {
        return Err(refuse("response_format and a forced tool_choice cannot be cut by stop strings: send no stop".to_string()));
    }
    Ok(Some(data::json_constraint::Constraint::new(tok.constraint_vocab(), grammar.into_shared(), stop.to_vec())))
}

/// The grammar of the one tool call `tool_choice` forces, on a chat format that writes calls as `<tool_call>` JSON
/// (`<tool_call>\n{"name": <the function>, "arguments": <its parameters>}\n</tool_call>`) or as a typed tool-call
/// message (`<|content_invoke_tool_json|>{"name": <the function>, "args": <its parameters>}<|end_message|>`). A named function's (or the
/// only tool's) arguments follow its `parameters` schema where that schema is in the subset a format compiles from,
/// otherwise any JSON object; `required` over several tools names one of them with any object. `None` when nothing is
/// forced, or the format writes calls another way (the forced call is then checked after generation).
fn forced_call(inv: &Invocation, req: &ParsedRequest, tok: &QwenBpe) -> Result<Option<data::json_constraint::Grammar>, String> {
    use data::json_constraint::{Frame, Grammar};
    use data::qwen_chat::TemplateFlavor;
    use qwen3::chat::ToolChoice;
    if !matches!(req.flavor, TemplateFlavor::Qwen3 | TemplateFlavor::JsonFramed | TemplateFlavor::TypedMessages) || req.raw {
        return Ok(None);
    }
    let tools: Vec<serde_json::Value> = qwen3::chat::parse_tools(inv.get_str("tools").as_deref())?.iter().filter_map(|t| serde_json::from_str(t).ok()).collect();
    let function = |t: &serde_json::Value| t.get("function").cloned().unwrap_or_else(|| t.clone());
    let name_of = |t: &serde_json::Value| function(t).get("name").and_then(|n| n.as_str()).map(str::to_string);
    let chosen: Vec<serde_json::Value> = match &req.tool_choice {
        ToolChoice::Auto | ToolChoice::None => return Ok(None),
        ToolChoice::Required => tools.clone(),
        ToolChoice::Named(name) => tools.iter().filter(|t| name_of(t).as_deref() == Some(name)).cloned().collect(),
    };
    if chosen.is_empty() {
        return Err("tool_choice names a function the request's tools do not define".to_string());
    }
    let names: Vec<serde_json::Value> = chosen.iter().filter_map(name_of).map(serde_json::Value::String).collect();
    let any_object = serde_json::json!({"type": "object"});
    let arguments = match chosen.as_slice() {
        [one] => function(one).get("parameters").cloned().filter(|schema| Grammar::framed(vec![Frame::Schema(schema.clone(), "parameters".into())]).is_ok()).unwrap_or(any_object),
        _ => any_object,
    };
    let call = |arguments_key: &str| Frame::Object(vec![("name".into(), serde_json::json!({"enum": names})), (arguments_key.into(), arguments.clone())]);
    let frame = if req.flavor == TemplateFlavor::TypedMessages {
        // One tool-call message: `{"name": ..., "args": ...}` between its content-kind token and the message end.
        vec![marker(tok, data::message_scan::TOOL_JSON), call("args"), marker(tok, data::message_scan::END_MESSAGE)]
    } else {
        vec![marker(tok, "<tool_call>"), Frame::Bytes(b"\n".to_vec()), call("arguments"), Frame::Bytes(b"\n".to_vec()), marker(tok, "</tool_call>")]
    };
    Grammar::framed(frame).map(Some)
}

/// A marker of a reply's wire form as the answer grammar writes it: the vocabulary's special token when it holds the
/// marker as one, its bytes otherwise.
fn marker(tok: &QwenBpe, text: &str) -> data::json_constraint::Frame {
    match tok.special_id(text) {
        Some(id) => data::json_constraint::Frame::Special(id),
        None => data::json_constraint::Frame::Bytes(text.as_bytes().to_vec()),
    }
}

/// The most tokens per generated position a policy trace may carry ([`with_token_capture`]'s
/// `policy_trace_top_log_probs`): the reply holds `max_new x` this many ids and figures.
pub const MAX_TRACE_TOP_LOG_PROBS: usize = 20;

/// The widest support per generated position a policy trace may carry ([`with_token_capture`]'s
/// `policy_trace_support`): the reply holds at most `max_new x` this many ids, one more figure and one offset per token.
pub const MAX_TRACE_SUPPORT: usize = 256;

/// `spec` with the token-capture parameters every action served through this
/// crate honours ([`Capture`]): one declaration, so a client of any surface
/// (HTTP, D-Bus) can ask for the same token facts.
pub fn with_token_capture(spec: ActionSpec) -> ActionSpec {
    spec.param(ParamSpec::new("logprobs", ParamType::Bool, "return the log-probability of each sampled token (completion_logprobs, with completion_token_ids)"))
        .param(ParamSpec::new("return_token_ids", ParamType::Bool, "return the prompt's and the completion's token ids (prompt_token_ids, completion_token_ids)"))
        .param(ParamSpec::new(
            "policy_trace",
            ParamType::Bool,
            "return the training-grade policy trace (policy_trace): prompt ids, generated ids (the stop token included) and their log-probabilities under the model's full, untruncated distribution at the request temperature, with the base and adapter that served them; refused where the decoder cannot score its own generation or the request reshapes the distribution (penalties, DRY, no-repeat, thinking budget)",
        ))
        .param(
            ParamSpec::new(
                "policy_trace_top_log_probs",
                ParamType::Int,
                "with policy_trace: also return, for every generated position, the K most probable token ids of the row it was drawn from and their log-probabilities under the whole row at the request temperature (generation_top_ids, generation_top_log_probs), computed with the same arithmetic as generation_log_probs in one scoring pass; refused where the decoder cannot report them",
            )
            .min(1.0)
            .max(MAX_TRACE_TOP_LOG_PROBS as f64),
        )
        .param(
            ParamSpec::new(
                "policy_trace_support",
                ParamType::Int,
                "with policy_trace: also return, for every generated position, the support its sampler drew it from - the token ids that survived top_k, top_p and min_p, best first, at most this many (generation_support_offsets, generation_support_ids) - and the token's log-probability under that support (generation_sampler_log_probs), from the arithmetic of the decode step that drew it; a draw that cuts nothing reports empty supports (the whole row); refused for a greedy request, a top_k above the cap, or a decoder whose decode cannot report it, and a draw that keeps more survivors than the cap fails the request",
            )
            .min(1.0)
            .max(MAX_TRACE_SUPPORT as f64),
        )
        .param(ParamSpec::new(
            "return_raw",
            ParamType::Bool,
            "return the completion exactly as the model wrote it (raw_output): every reasoning, tool-call and control marker, ending with the stop token if one ended it; the chat fields are parsed from this text",
        ))
}

/// `spec` with the sampling parameters it declares defaulting to what the checkpoint declares
/// ([`data::generation::SamplingDefaults`]) instead of the action's own constants, so a request that omits
/// `temp`, `top_k` or `top_p` samples the way the model's authors recommend and a client reading the manifest
/// sees the value it will get. A chat action (one taking `messages` with `temp`, `top_k` and `top_p`) whose
/// checkpoint leaves a setting undeclared gets [`data::generation::SamplingDefaults::CHAT_FALLBACK`] for it, not the
/// action's greedy constants. A setting the checkpoint declares and the action has no parameter for cannot be
/// applied: it is logged, not dropped silently.
pub fn with_sampling_defaults(mut spec: ActionSpec, label: &str, declared: &data::generation::SamplingDefaults) -> ActionSpec {
    let has = |name: &str| spec.params.iter().any(|p| p.name == name);
    let chat = ["messages", "temp", "top_k", "top_p"].iter().all(|n| has(n));
    let defaults = &if chat { declared.or(data::generation::SamplingDefaults::CHAT_FALLBACK) } else { *declared };
    let declared: [(&str, Option<serde_json::Value>); 5] = [
        ("temp", defaults.temp.map(decimal)),
        ("top_k", defaults.top_k.map(|v| serde_json::json!(v))),
        ("top_p", defaults.top_p.map(decimal)),
        ("min_p", defaults.min_p.map(decimal)),
        ("repetition_penalty", defaults.repetition_penalty.map(decimal)),
    ];
    for (name, value) in declared {
        let Some(value) = value else { continue };
        match spec.params.iter_mut().find(|p| p.name == name) {
            Some(param) => param.default = Some(value),
            None => residency::log::warn(&format!("{label}: the checkpoint declares {name} {value} as its default, but action '{}' has no '{name}' parameter to carry it", spec.name)),
        }
    }
    spec
}

/// The shortest decimal of an f32 as a JSON number, so 0.95 reads as 0.95 and not as the f64 nearest the f32; it
/// parses back to the same f32.
fn decimal(v: f32) -> serde_json::Value {
    serde_json::json!(v.to_string().parse::<f64>().unwrap_or(f64::from(v)))
}

/// The settings a request's tokens were drawn with, keyed by the `generate` params that set them: `temp` (`<= 0` is
/// greedy), `top_k` (`0` keeps every token), `top_p` (`>= 1` keeps every token) and `min_p` (`0` keeps every token),
/// exactly as the scheduler applies them, after the action's defaults (the checkpoint's declared ones included) and
/// the parse. The seed is the outcome's own `seed`. A surface renames the keys to its request fields.
pub fn sampler_settings(sample: &model::serve::SampleParams) -> serde_json::Value {
    serde_json::json!({ "temp": decimal(sample.temp), "top_k": sample.top_k, "top_p": decimal(sample.top_p), "min_p": decimal(sample.min_p) })
}

impl Capture {
    fn of(inv: &Invocation, prompt: &[u32]) -> Capture {
        let logprobs = inv.get_bool("logprobs").unwrap_or(false);
        let token_ids = inv.get_bool("return_token_ids").unwrap_or(false);
        let raw = inv.get_bool("return_raw").unwrap_or(false);
        let trace = inv.get_bool("policy_trace").unwrap_or(false);
        Capture { logprobs, token_ids, raw, trace: None, top: inv.get_i64("policy_trace_top_log_probs").map_or(0, |k| k as usize), support: inv.get_i64("policy_trace_support").map_or(0, |n| n as usize), prompt: if token_ids || trace { prompt.to_vec() } else { Vec::new() } }
    }

    /// Why this request's policy trace cannot be the sampling policy's, when it asked for one.
    fn trace_refusal(inv: &Invocation, sampler: &model::serve::SampleParams, scores: bool, scores_top: bool, reports_supports: bool) -> Option<String> {
        use capability::failure::{tag, FailureClass};
        let top = inv.get_i64("policy_trace_top_log_probs").is_some();
        let support = inv.get_i64("policy_trace_support");
        if !inv.get_bool("policy_trace").unwrap_or(false) {
            if support.is_some() {
                return Some(tag(FailureClass::InvalidRequest, "policy_trace_support: it is the sampler support of a policy trace, so the request must set policy_trace"));
            }
            return top.then(|| tag(FailureClass::InvalidRequest, "policy_trace_top_log_probs: it is the top list of a policy trace, so the request must set policy_trace"));
        }
        if let Some(cap) = support {
            if sampler.is_greedy() {
                return Some(tag(FailureClass::InvalidRequest, "policy_trace_support: a greedy request (temp 0) draws no token from a sampler, so it has no support to replay"));
            }
            if sampler.top_k as i64 > cap {
                return Some(tag(FailureClass::InvalidRequest, format!("policy_trace_support: the sampler keeps top_k {} tokens, more than the support cap {cap}; raise policy_trace_support to at least top_k", sampler.top_k)));
            }
            if !reports_supports {
                return Some(tag(FailureClass::UnsupportedCapability, "policy_trace_support: this model's decode does not draw from rows it reads back, so it cannot report the support a cut draw kept"));
            }
        }
        if top && scores && !scores_top {
            return Some(capability::failure::tag(capability::failure::FailureClass::UnsupportedCapability, "policy_trace_top_log_probs: this model's scoring pass reports only the scored token's log-probability, not the most probable tokens of its row"));
        }
        if !scores {
            return Some(capability::failure::tag(capability::failure::FailureClass::UnsupportedCapability, "policy_trace: this model cannot score its own generation, so it cannot return full-distribution log-probabilities"));
        }
        let reshaped = if sampler.has_processors() {
            "penalties, DRY or no-repeat bans"
        } else if sampler.constrained {
            "a response_format or a forced tool call"
        } else if sampler.thinking.is_some() {
            "a thinking budget"
        } else {
            return None;
        };
        Some(capability::failure::tag(capability::failure::FailureClass::InvalidRequest, format!("policy_trace: the request sets {reshaped}, which reshape the distribution the tokens are drawn from; the trace would not be the sampling policy's")))
    }

    /// `outcome` with what the scheduler knows of the request added: how many prompt tokens its prefix cache
    /// served (`cached_tokens`, always) and, on request, the ids, log-probabilities and the raw text.
    /// `raw_output` is the decode of every generated token followed by the stop token that ended the
    /// sequence (which the scheduler withholds from `tokens`), so it shows what the model wrote even where the
    /// chat scanner reads it differently.
    fn attach(&self, outcome: capability::Outcome, tok: &QwenBpe, tokens: &[u32], logprobs: &[f32], completion: model::serve::Completion) -> capability::Outcome {
        let mut outcome = outcome.set("cached_tokens", serde_json::json!(completion.cached_tokens)).set("resources", resources(&completion.timing));
        if self.raw {
            let mut ended = tokens.to_vec();
            ended.extend(completion.stop_token);
            outcome = outcome.set("raw_output", serde_json::json!(tok.decode(&ended)));
            if let Some(stop) = completion.stop_token {
                outcome = outcome.set("stop_token", serde_json::json!(stop));
            }
        }
        if self.token_ids {
            outcome = outcome.set("prompt_token_ids", serde_json::json!(self.prompt)).set("completion_token_ids", serde_json::json!(tokens));
        }
        if self.logprobs {
            outcome = outcome.set("completion_logprobs", serde_json::json!(logprobs));
            if !self.token_ids {
                outcome = outcome.set("completion_token_ids", serde_json::json!(tokens));
            }
        }
        outcome
    }
}

/// What a request cost the scheduler ([`model::serve::SequenceTiming`]) as an outcome reports it, in milliseconds:
/// `queue_ms`, `prefill_ms` (to its first token), `decode_ms` and `compute_ms` (its share of the decoder's steps).
pub fn resources(timing: &model::serve::SequenceTiming) -> serde_json::Value {
    let ms = |s: f64| (s * 1000.0 * 1000.0).round() / 1000.0;
    serde_json::json!({
        "queue_ms": ms(timing.queue_s),
        "prefill_ms": ms(timing.prefill_s),
        "decode_ms": ms(timing.decode_s),
        "compute_ms": ms(timing.compute_s),
    })
}

/// The requests of one `run_batch` / `run_open` call on a persistent
/// scheduler: they are admitted into it (at the start, or later between
/// steps), streamed and finished here. A job is addressed by its index in
/// arrival order.
struct Group<'a, D: PagedDecoder> {
    sched: &'a mut Scheduler<D>,
    front: &'a dyn Frontend,
    jobs: Vec<Job>,
    /// Indices of jobs still running in the scheduler.
    open: std::collections::HashSet<usize>,
    /// Jobs whose request is still being built in the background, in arrival order, with the adapter each runs under.
    encoding: Vec<(usize, Encoding, Option<model::serve::AdapterId>)>,
    /// Finished jobs whose policy trace waits for the decoder to be ready to score ([`PagedDecoder::scoring_ready`]).
    awaiting: Vec<AwaitingTrace>,
}

/// A finished job whose policy trace is not scored yet.
struct AwaitingTrace {
    bi: usize,
    outcome: capability::Outcome,
    generated: Vec<u32>,
    since: std::time::Instant,
}

/// The longest a finished request waits for its policy trace to be scored (a prompt being read in holds the decoder's
/// scoring pass off), before it fails as unavailable instead of waiting on.
const TRACE_WAIT: std::time::Duration = std::time::Duration::from_secs(600);

impl<'a, D: PagedDecoder> Group<'a, D> {
    fn new(sched: &'a mut Scheduler<D>, front: &'a dyn Frontend) -> Self {
        Group { sched, front, jobs: Vec::new(), open: std::collections::HashSet::new(), encoding: Vec::new(), awaiting: Vec::new() }
    }

    /// Admit one request. A request that cannot even be parsed or routed has
    /// its error back at once; otherwise it is queued in the scheduler and
    /// `None` is returned.
    fn admit(&mut self, inv: &Invocation, progress: &mut dyn FnMut(usize, Progress)) -> (usize, Option<ActionResult>) {
        let bi = self.jobs.len();
        // The job remembers the request's parameters and cancellation, not its payload: a page's pixels are tens of
        // megabytes, copied here on the thread that is decoding other requests.
        let mut job = Job { invocation: inv.without_blobs(), seq: None, id: None, identity: self.front.release(), capture: Capture::default(), base_digest: self.front.base_digest(), adapter: None, sample: None, replay: None };
        // A request cancelled before admission is answered before it is parsed, encoded or queued.
        if let Err(e) = inv.cancel.check() {
            self.jobs.push(job);
            return (bi, Some(Err(e)));
        }
        // A name the bank no longer holds is the caller's "no model", never
        // the base's answer under another name.
        let adapter = match self.front.route(inv) {
            Ok(Some((adapter, identity))) => {
                job.identity = Some(identity);
                Some(adapter)
            }
            Ok(None) => None,
            Err(e) => {
                self.jobs.push(job);
                return (bi, Some(Err(e)));
            }
        };
        // A request whose encoder runs in the background is queued behind it and admitted when its rows
        // exist, under its adapter if it has one.
        if let Some(rx) = self.front.parse_in_background(inv) {
            self.jobs.push(job);
            self.encoding.push((bi, rx, adapter));
            return (bi, None);
        }
        let parsed = self.front.parse_embedded(inv);
        self.submit(bi, job, adapter, parsed, progress)
    }

    /// Queue a parsed request in the scheduler (or return its parse error).
    fn submit(
        &mut self,
        bi: usize,
        mut job: Job,
        adapter: Option<model::serve::AdapterId>,
        parsed: Result<(ParsedRequest, Option<PromptEmbeds>), String>,
        progress: &mut dyn FnMut(usize, Progress),
    ) -> (usize, Option<ActionResult>) {
        let inv = job.invocation.clone();
        match parsed {
            Ok((mut req, embeds)) => {
                let max_new = req.bound_to(self.sched.sequence_capacity());
                let seed = req.seed;
                job.capture = Capture::of(&inv, &req.ids);
                job.replay = req.history.as_ref().map(|history| ReplayContext {
                    prefill: req.ids[req.ids.len() - req.prefill_len..].to_vec(),
                    context_len: req.ids.len(),
                    context_hash: data::replay::context_hash(&req.ids),
                    history: history.to_json(),
                });
                // `ignore_eos` generates to the token budget: the end-of-sequence ids are not stop tokens for this request.
                let stop = if inv.get_bool("ignore_eos").unwrap_or(false) { Vec::new() } else { self.front.stop().to_vec() };
                let constraint = match answer_constraint(&inv, &req, self.front.tok(), &stop) {
                    Ok(c) => c,
                    Err(why) => {
                        self.set_job(bi, job);
                        return (bi, Some(Err(why)));
                    }
                };
                // The decode steps report the top lists a trace asks for, where the draw is over the whole row.
                let sample = model::serve::SampleParams { trace_top: job.capture.top, trace_support: job.capture.support, constrained: constraint.is_some(), ..req.sampler };
                if let Some(why) = Capture::trace_refusal(&inv, &sample, self.sched.scores_continuations(), self.sched.scores_top_log_probs(), self.sched.reports_sampler_supports()) {
                    self.set_job(bi, job);
                    return (bi, Some(Err(why)));
                }
                job.capture.trace = inv.get_bool("policy_trace").unwrap_or(false).then_some(if sample.temp > 0.0 { sample.temp } else { 1.0 });
                job.adapter = adapter;
                job.sample = Some(sample);
                let seq = SeqState::new(&req, inv.cancel.clone());
                let request = Request { prompt: req.ids, max_new, stop };
                // The caller's scope is the request's security domain: its prefix reuse is confined to what the same
                // scope prefilled.
                let domain = self.sched.domain_of(&inv.scope);
                let submission = Submission {
                    domain,
                    adapter,
                    embeds: embeds.map(std::sync::Arc::new),
                    sample,
                    seed,
                    constraint: constraint.map(|c| Box::new(c) as Box<dyn model::serve::TokenConstraint>),
                    ..Submission::new(request)
                };
                let id = self.sched.submit_with(submission);
                progress(bi, Progress::step(0, max_new as u32, "generating"));
                job.seq = Some(seq);
                job.id = Some(id);
                self.set_job(bi, job);
                self.open.insert(bi);
                (bi, None)
            }
            Err(e) => {
                self.set_job(bi, job);
                (bi, Some(Err(e)))
            }
        }
    }

    /// Store `job` at its index: a new job is appended, one that waited on its encoder replaces its placeholder.
    fn set_job(&mut self, bi: usize, job: Job) {
        if bi == self.jobs.len() {
            self.jobs.push(job);
        } else {
            self.jobs[bi] = job;
        }
    }

    /// Admit every background-built request that is ready, in arrival order; with `wait` and none
    /// ready, block on the oldest (nothing else is running, so there is nothing to overlap).
    fn poll_encoding(&mut self, wait: bool, progress: &mut dyn FnMut(usize, Progress)) -> Vec<(usize, ActionResult)> {
        let mut done: Vec<(usize, ActionResult)> = Vec::new();
        let mut i = 0;
        let mut blocked = false;
        while i < self.encoding.len() {
            let received = match self.encoding[i].1.try_recv() {
                Ok(r) => Some(r),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(Err(format!("{}: the encoder stopped", self.front.label()))),
                Err(std::sync::mpsc::TryRecvError::Empty) if wait && !blocked && done.is_empty() && self.open.is_empty() => {
                    blocked = true;
                    Some(self.encoding[i].1.recv().unwrap_or_else(|_| Err(format!("{}: the encoder stopped", self.front.label()))))
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
            };
            let Some(parsed) = received else {
                i += 1;
                continue;
            };
            let (bi, _, adapter) = self.encoding.remove(i);
            let job = std::mem::replace(&mut self.jobs[bi], Job::placeholder());
            if let (_, Some(result)) = self.submit(bi, job, adapter, parsed, progress) {
                done.push((bi, result));
            }
        }
        done
    }

    /// Why a request can never be served by this group's scheduler, in the words its caller
    /// gets: a route or parse failure (an unknown adapter, a malformed message, a template
    /// error), or a request the scheduler would refuse at admission (too long for the
    /// engine, a token outside the vocabulary, an adapter it does not hold). `None` when it
    /// may be queued.
    fn refusal(&mut self, inv: &Invocation) -> Option<String> {
        let adapter = match self.front.route(inv) {
            Ok(Some((adapter, _))) => Some(adapter),
            Ok(None) => None,
            Err(e) => return Some(e),
        };
        if self.front.encodes_inputs() {
            return None;
        }
        let req = match self.front.parse(inv) {
            Ok(req) => req,
            Err(e) => return Some(e),
        };
        let max_new = req.max_new_within(self.sched.sequence_capacity());
        let request = Request { prompt: req.ids, max_new, stop: Vec::new() };
        self.sched.refusal(&request, adapter).map(|reason| self.front.rejection(inv, &reason))
    }

    /// Jobs still running.
    fn live(&self) -> usize {
        self.open.len() + self.encoding.len() + self.awaiting.len()
    }

    /// What served the reply: the adapter that answered, the sampler settings it was drawn with ([`sampler_settings`])
    /// and, when known, the base checkpoint's digest, the backend it ran on and the engine version.
    fn named(outcome: capability::Outcome, job: &Job) -> capability::Outcome {
        let mut outcome = outcome.set("backend", serde_json::json!(gpu_core::backend_name())).set("engine", serde_json::json!(concat!("brain ", env!("CARGO_PKG_VERSION"))));
        if let Some(sample) = &job.sample {
            outcome = outcome.set("sampler", sampler_settings(sample));
        }
        if let Some(digest) = &job.base_digest {
            outcome = outcome.set("base_digest", serde_json::json!(digest));
        }
        match &job.identity {
            Some(identity) => outcome.set("adapter", identity.to_json()),
            None => outcome,
        }
    }

    /// The outcome of a finished job: the sequence's own (text, reasoning, tool calls, finish reason), who served
    /// it, and what the request asked to get back. A generation the chat scanner could not read cleanly is
    /// logged, so a reply that lost a tool call is visible on the server and not only in the outcome.
    #[allow(clippy::too_many_arguments)]
    fn conclude(job: &Job, label: &str, seq: SeqState, tok: &QwenBpe, tokens: &[u32], logprobs: &[f32], completion: model::serve::Completion, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        let mut outcome = Self::named(seq.finish(tok, tokens, progress)?, job);
        // A chat answer carries what was sampled, for the client to echo back on this message: the next prompt then
        // holds the answer as these ids (`data::replay`).
        if let Some(replay) = &job.replay {
            let mut token_ids = tokens.to_vec();
            token_ids.extend(completion.stop_token);
            let finish = outcome.outputs.get("finish_reason").and_then(|v| v.as_str()).unwrap_or_default().to_string();
            let sampled = data::replay::Sampled { token_ids, prefill_token_ids: replay.prefill.clone(), finish, tokenizer_digest: tok.digest().map(str::to_string), context_len: replay.context_len, context_hash: replay.context_hash.clone() };
            outcome = outcome.set("sampled", sampled.to_json()).set("history", replay.history.clone());
        }
        if let Some(anomalies) = outcome.outputs.get("scan_anomalies") {
            residency::log::warn(&format!("{label}: a generation of {} tokens did not read as clean chat output: {anomalies}", tokens.len()));
        }
        Ok(job.capture.attach(outcome, tok, tokens, logprobs, completion))
    }

    /// [`Self::conclude`] for job `bi`. A request that asked for a policy trace is not final yet: it waits in
    /// [`Self::awaiting`] until [`Self::score_awaiting`] has scored its prompt and generation (`None`).
    #[allow(clippy::too_many_arguments)]
    fn conclude_scored(&mut self, bi: usize, seq: SeqState, toks: &[u32], logprobs: &[f32], trace: Option<Vec<f32>>, top_lists: Option<Vec<Vec<(u32, f32)>>>, supports: Option<model::serve::Supports>, completion: model::serve::Completion, progress: &mut dyn FnMut(usize, Progress)) -> Option<ActionResult> {
        let tok = self.front.tok();
        let outcome = match Self::conclude(&self.jobs[bi], self.front.label(), seq, tok, toks, logprobs, completion, &mut |p| progress(bi, p)) {
            Ok(outcome) => outcome,
            Err(e) => return Some(Err(e)),
        };
        if self.jobs[bi].capture.trace.is_none() {
            return Some(Ok(outcome));
        }
        // The stop token that ended the sequence is part of what a trainer trains, so it is traced with the tokens.
        let mut generated = toks.to_vec();
        generated.extend(completion.stop_token);
        // A draw whose every token the decode steps reported under the whole row at the request temperature (top-k,
        // top-p and min-p cuts included) already carries its trace: those figures are the behaviour policy, from the
        // arithmetic that drew the tokens, with no second prefill on the lane. A scoring pass would recompute them on
        // other kernels and another batch shape, which round differently on a card (knowledge #446) and, run
        // serially for every reply, left a loaded lane host-bound (knowledge #528).
        let wants_top = self.jobs[bi].capture.top > 0;
        // A cut draw that asked for its support is reported from the decode steps that drew it or not at all: a scoring
        // pass cannot know which survivors a draw kept.
        if self.jobs[bi].capture.support > 0 && self.jobs[bi].sample.as_ref().is_some_and(|s| self.sched.draw_reports_support(s)) {
            return Some(self.with_decoded_support(bi, outcome, generated, logprobs, &completion, trace, top_lists, supports));
        }
        if let Some(traced) = trace.filter(|t| t.len() == generated.len()) {
            // A request that asked for the top lists takes the decode's only when the decode reported every row's list
            // (a draw over the whole row): the figures and the lists are then one arithmetic, and no scoring pass runs.
            let lists = top_lists.filter(|l| l.len() == generated.len());
            if !wants_top || lists.is_some() {
                let prompt = self.jobs[bi].capture.prompt.clone();
                return Some(Ok(self.with_trace(bi, outcome, prompt, generated, traced, lists, None, "decode")));
            }
        }
        // A whole-distribution draw whose steps did not all report it still has the sampler's own figures, which are the
        // whole row's when nothing cut it.
        let decoded = !wants_top && self.jobs[bi].sample.as_ref().is_some_and(|s| self.sched.reports_whole_distribution_logprobs(s)) && logprobs.len() == toks.len() && completion.stop_token.is_some() == completion.stop_logprob.is_some();
        if decoded {
            let mut traced = logprobs.to_vec();
            traced.extend(completion.stop_logprob);
            let prompt = self.jobs[bi].capture.prompt.clone();
            return Some(Ok(self.with_trace(bi, outcome, prompt, generated, traced, None, None, "decode")));
        }
        self.awaiting.push(AwaitingTrace { bi, outcome, generated, since: std::time::Instant::now() });
        None
    }

    /// The policy trace of a cut draw that asked for its support ([`Capture::support`]), from the decode steps alone: the
    /// whole-row figures, the sampler's figures under each token's support and the supports, with the top lists when
    /// asked. A position whose step reported no support, or whose draw kept more survivors than the cap, fails the
    /// request by name.
    #[allow(clippy::too_many_arguments)]
    fn with_decoded_support(&self, bi: usize, outcome: capability::Outcome, generated: Vec<u32>, logprobs: &[f32], completion: &model::serve::Completion, trace: Option<Vec<f32>>, top_lists: Option<Vec<Vec<(u32, f32)>>>, supports: Option<model::serve::Supports>) -> ActionResult {
        use capability::failure::{tag, FailureClass};
        let label = self.front.label();
        let cap = self.jobs[bi].capture.support;
        let unreported = |position: usize| tag(FailureClass::UnsupportedCapability, format!("{label}: policy_trace_support: generated position {position} was not drawn by a decode step that reports its support (a speculated, forced or host-sampled token), and a scoring pass cannot know which survivors a draw kept"));
        let supports = match supports {
            Some(Ok(lists)) if lists.len() == generated.len() => lists,
            Some(Ok(lists)) => return Err(unreported(lists.len())),
            Some(Err(model::serve::SupportGap::Overflow { position })) => return Err(tag(FailureClass::InvalidRequest, format!("{label}: policy_trace_support: the draw of generated position {position} kept more than {cap} tokens (the support cap); raise policy_trace_support or narrow top_p / min_p"))),
            Some(Err(model::serve::SupportGap::Unreported { position })) => return Err(unreported(position)),
            None => return Err(unreported(0)),
        };
        let mut sampler = logprobs.to_vec();
        sampler.extend(completion.stop_logprob.filter(|_| completion.stop_token.is_some()));
        let Some(whole) = trace.filter(|t| t.len() == generated.len() && sampler.len() == generated.len()) else {
            return Err(unreported(sampler.len().min(generated.len())));
        };
        let wants_top = self.jobs[bi].capture.top > 0;
        let lists = top_lists.filter(|l| l.len() == generated.len());
        if wants_top && lists.is_none() {
            return Err(tag(FailureClass::UnsupportedCapability, format!("{label}: policy_trace_top_log_probs: a cut draw that reports its support takes its top list from its own candidates, and this decode reported none")));
        }
        let prompt = self.jobs[bi].capture.prompt.clone();
        Ok(self.with_trace(bi, outcome, prompt, generated, whole, lists, Some((sampler, supports)), "decode"))
    }

    /// `outcome` with job `bi`'s policy trace: its prompt and generated ids, a log-probability per generated id at the
    /// request temperature, where those came from (`decode`: the decode steps that drew the tokens; `score`: a
    /// teacher-forced pass after the generation) and the identity of the tokenizer and prompt path. A request that asked
    /// for its sampler's support carries the sampler's figure of each token and the support it was drawn from
    /// (`support`: from a cut draw's decode steps; `None`: a draw that cut nothing, whose support is the whole row, so
    /// every range is empty and the sampler's figure is the whole row's).
    #[allow(clippy::too_many_arguments)]
    fn with_trace(&self, bi: usize, outcome: capability::Outcome, prompt: Vec<u32>, generated: Vec<u32>, log_probs: Vec<f32>, top: Option<Vec<Vec<(u32, f32)>>>, support: Option<(Vec<f32>, Vec<Vec<u32>>)>, source: &str) -> capability::Outcome {
        let temperature = self.jobs[bi].capture.trace.expect("only a traced request has a trace");
        let mut trace = serde_json::json!({
            "prompt_token_ids": prompt,
            "generation_token_ids": generated,
            "generation_log_probs": log_probs,
            "log_prob_temperature": temperature,
            "log_prob_source": source,
            "tokenizer_digest": self.front.tokenizer_digest(),
            "chat_template_digest": self.front.chat_template_digest(),
        });
        if let Some(top) = top {
            trace["top_log_probs"] = serde_json::json!(self.jobs[bi].capture.top);
            trace["generation_top_ids"] = top.iter().map(|row| row.iter().map(|e| e.0).collect::<Vec<_>>()).collect::<Vec<_>>().into();
            trace["generation_top_log_probs"] = top.iter().map(|row| row.iter().map(|e| e.1).collect::<Vec<_>>()).collect::<Vec<_>>().into();
        }
        let cap = self.jobs[bi].capture.support;
        if cap > 0 {
            let (sampler, supports) = support.unwrap_or_else(|| (log_probs.clone(), vec![Vec::new(); generated.len()]));
            let mut offsets = Vec::with_capacity(supports.len() + 1);
            offsets.push(0u64);
            for ids in &supports {
                offsets.push(offsets[offsets.len() - 1] + ids.len() as u64);
            }
            trace["support_cap"] = serde_json::json!(cap);
            trace["generation_sampler_log_probs"] = serde_json::json!(sampler);
            trace["generation_support_offsets"] = serde_json::json!(offsets);
            trace["generation_support_ids"] = serde_json::json!(supports.into_iter().flatten().collect::<Vec<u32>>());
        }
        outcome.set("policy_trace", trace)
    }

    /// Score the policy trace of every finished request that waits for one, as far as the decoder is ready: the full
    /// distribution at the request temperature of its prompt and generated ids, under the adapter it ran with
    /// ([`Scheduler::score_continuation`]), with the identity of the tokenizer and prompt path. A request whose trace cannot
    /// be scored fails as a whole: a rollout without its trace is no rollout.
    fn score_awaiting(&mut self, finished: &mut Vec<(usize, ActionResult)>) {
        let mut waiting = Vec::new();
        for pending in std::mem::take(&mut self.awaiting) {
            if !self.sched.scoring_ready() {
                if pending.since.elapsed() > TRACE_WAIT {
                    let why = format!("{}: policy_trace: the decoder stayed busy reading prompts in for {} s", self.front.label(), TRACE_WAIT.as_secs());
                    finished.push((pending.bi, Err(capability::failure::tag(capability::failure::FailureClass::Unavailable, why))));
                } else {
                    waiting.push(pending);
                }
                continue;
            }
            let AwaitingTrace { bi, outcome, generated, .. } = pending;
            let temperature = self.jobs[bi].capture.trace.expect("only a traced request waits");
            let prompt = self.jobs[bi].capture.prompt.clone();
            let mut all = prompt.clone();
            all.extend(&generated);
            let adapter = self.jobs[bi].adapter;
            let top = self.jobs[bi].capture.top;
            let label = self.front.label().to_string();
            let unavailable = |e: String| capability::failure::tag(capability::failure::FailureClass::Unavailable, format!("{label}: policy_trace: {e}"));
            let result = if top > 0 {
                self.sched.score_continuation_top(adapter, &all, prompt.len(), temperature, top).map_err(unavailable).map(|scored| {
                    let log_probs = scored.iter().map(|s| s.log_prob).collect();
                    let top = scored.into_iter().map(|s| s.top).collect();
                    self.with_trace(bi, outcome, prompt, generated, log_probs, Some(top), None, "score")
                })
            } else {
                self.sched.score_continuation(adapter, &all, prompt.len(), temperature).map_err(unavailable).map(|scored| self.with_trace(bi, outcome, prompt, generated, scored, None, None, "score"))
            };
            finished.push((bi, result));
        }
        self.awaiting = waiting;
    }

    /// One iteration: stream each open job's new suffix and check its stop
    /// strings and cancellation (a triggered job is cancelled and finished at
    /// once - `Scheduler::cancel` returns its tokens so far and reclaims its
    /// blocks), then ONE scheduler step (admissions, then a single batched
    /// decode over every running sequence). Returns the jobs that finished.
    /// A request refused at admission never completes, so its error is
    /// delivered from the step report instead of leaving the group waiting.
    fn pump(&mut self, progress: &mut dyn FnMut(usize, Progress)) -> Vec<(usize, ActionResult)> {
        let tok = self.front.tok();
        let mut finished: Vec<(usize, ActionResult)> = Vec::new();
        self.score_awaiting(&mut finished);
        let mut order: Vec<usize> = self.open.iter().copied().collect();
        order.sort_unstable();
        // Stream every open job from one pass over the scheduler's sequences (O(open jobs), not a find
        // per job); the jobs that stopped are cancelled and concluded after, once its borrow is released.
        let mut stopped: Vec<usize> = Vec::new();
        {
            let streams = self.sched.streams();
            for bi in order {
                let id = self.jobs[bi].id.expect("an open job is scheduled");
                // A request that has not started decoding (it waits for a slot or its prompt is being read) has no
                // tokens yet but is still asked whether its client has gone: it would otherwise be read in whole first.
                let all_tokens: &[u32] = streams.get(&id).copied().unwrap_or(&[]);
                let seq = self.jobs[bi].seq.as_mut().expect("an open job has its stream");
                if seq.advance(tok, all_tokens, &mut |p| progress(bi, p)) {
                    stopped.push(bi);
                }
            }
        }
        for bi in stopped {
            let id = self.jobs[bi].id.expect("an open job is scheduled");
            let completion = self.sched.completion_of(id);
            let trace = self.sched.trace_logprobs_of(id);
            let top_lists = self.sched.trace_top_lists_of(id);
            let supports = self.sched.trace_supports_of(id);
            let (toks, logprobs) = self.sched.cancel_detailed(id).unwrap_or_default();
            let seq = self.jobs[bi].seq.take().expect("checked above");
            let result = self.conclude_scored(bi, seq, &toks, &logprobs, trace, top_lists, supports, completion, progress);
            self.open.remove(&bi);
            finished.extend(result.map(|r| (bi, r)));
        }
        if self.open.is_empty() {
            return finished;
        }
        let report = self.sched.step_report();
        // Gated: a decode loop calls this once per token, so an unconditional
        // `format!` would cost real throughput even with nothing printed.
        if residency::log::verbosity() >= 3 {
            residency::log::debug(&format!(
                "{} batch step: {} running, {} waiting, admitted={}, produced={}, finished={}, rejected={}, demoted={}, promoted={}, recomputed={}",
                self.front.label(),
                self.sched.running_len(),
                self.sched.waiting_len(),
                report.admitted.len(),
                report.produced.len(),
                report.finished.len(),
                report.rejected.len(),
                report.demoted.len(),
                report.promoted.len(),
                report.recomputed.len(),
            ));
        }
        let job_of = |jobs: &[Job], id: u64| jobs.iter().position(|j| j.id == Some(id)).expect("a scheduler id belongs to this group");
        for (id, reason) in report.rejected {
            let bi = job_of(&self.jobs, id);
            self.jobs[bi].seq = None;
            self.open.remove(&bi);
            finished.push((bi, Err(self.front.rejection(&self.jobs[bi].invocation, &reason))));
        }
        let mut logprobs_of: std::collections::HashMap<u64, Vec<f32>> = report.completed_logprobs.into_iter().collect();
        let mut meta_of: std::collections::HashMap<u64, model::serve::Completion> = report.completed_meta.into_iter().collect();
        let mut trace_of: std::collections::HashMap<u64, Vec<f32>> = report.completed_traces.into_iter().collect();
        let mut top_of: std::collections::HashMap<u64, Vec<Vec<(u32, f32)>>> = report.completed_top_lists.into_iter().collect();
        let mut supports_of: std::collections::HashMap<u64, model::serve::Supports> = report.completed_supports.into_iter().collect();
        for (id, toks) in report.completed {
            let bi = job_of(&self.jobs, id);
            let logprobs = logprobs_of.remove(&id).unwrap_or_default();
            if let Some(seq) = self.jobs[bi].seq.take() {
                let completion = meta_of.remove(&id).unwrap_or_default();
                let result = self.conclude_scored(bi, seq, &toks, &logprobs, trace_of.remove(&id), top_of.remove(&id), supports_of.remove(&id), completion, progress);
                finished.extend(result.map(|r| (bi, r)));
            }
            self.open.remove(&bi);
        }
        finished
    }
}

/// Drive every invocation in `invs` to completion on the SAME persistent
/// `sched` (built once at activation, so the KV pool and prefix cache are
/// shared and reused across calls). One result per invocation, in order. See
/// [`Group::pump`] for what an iteration does.
pub fn run_batch_scheduled<D: PagedDecoder>(
    sched: &mut Scheduler<D>,
    front: &dyn Frontend,
    invs: &[Invocation],
    progress: &mut dyn FnMut(usize, Progress),
) -> Vec<ActionResult> {
    residency::log::info(&format!("{} batch: {} request(s) admitted to the scheduler", front.label(), invs.len()));
    let mut group = Group::new(sched, front);
    let mut results: Vec<Option<ActionResult>> = vec![None; invs.len()];
    for inv in invs {
        let (bi, immediate) = group.admit(inv, progress);
        results[bi] = immediate;
    }
    while group.live() > 0 {
        for (bi, result) in group.poll_encoding(group.open.is_empty(), progress) {
            results[bi] = Some(result);
        }
        for (bi, result) in group.pump(progress) {
            results[bi] = Some(result);
        }
    }
    results.into_iter().map(|r| r.expect("every batch index resolved")).collect()
}

/// [`run_batch_scheduled`] as an OPEN group: besides `invs`, jobs the feed
/// delivers while the group runs are admitted into the scheduler between
/// steps (up to `capacity` running at once), and every job's result is handed
/// to the feed the moment it is final. Returns when nothing is running and the
/// feed has closed - continuous batching across everything queued for the
/// instance, not only what was queued when the call began.
///
/// `refresh` brings the decoder's registries in line with the frontend's routes whenever the frontend
/// is [stale](Frontend::stale) as a request is about to be admitted, so it runs between steps, never inside one.
pub fn run_open_scheduled<D: PagedDecoder>(
    sched: &mut Scheduler<D>,
    front: &dyn Frontend,
    invs: &[Invocation],
    capacity: usize,
    progress: &mut dyn FnMut(usize, Progress),
    feed: &mut dyn JobFeed,
    refresh: &mut dyn FnMut(&mut D),
) {
    residency::log::info(&format!("{} open batch: {} request(s) admitted to the scheduler", front.label(), invs.len()));
    let mut group = Group::new(sched, front);
    // The instance is locked while the group runs, so its metrics reach `/health` only as published here (knowledge
    // #608): after a scheduler pass, at most every `METRICS_PUBLISH_INTERVAL`.
    let mut published: Option<std::time::Instant> = None;
    for inv in invs {
        let (bi, immediate) = admit_fresh(&mut group, inv, progress, refresh);
        if let Some(result) = immediate {
            feed.finish(bi, result);
        }
    }
    loop {
        // Free slots are filled first: admission refuses a request that can never run with the
        // same message, so screening one about to be taken would only parse it twice.
        for inv in feed.take(capacity.saturating_sub(group.live())) {
            let (bi, immediate) = admit_fresh(&mut group, &inv, progress, refresh);
            if let Some(result) = immediate {
                feed.finish(bi, result);
            }
        }
        // Whatever still waits for a slot is asked whether it can ever run: a request that
        // cannot is answered now, not after the running ones finish.
        feed.screen(&mut |inv| group.refusal(inv));
        if group.live() == 0 {
            if feed.close() {
                return;
            }
            continue;
        }
        for (bi, result) in group.poll_encoding(group.open.is_empty(), progress) {
            feed.finish(bi, result);
        }
        for (bi, result) in group.pump(progress) {
            feed.finish(bi, result);
        }
        if published.is_none_or(|at| at.elapsed() >= residency::METRICS_PUBLISH_INTERVAL) {
            feed.publish(scheduler_metrics(group.sched));
            published = Some(std::time::Instant::now());
        }
    }
}

/// [`Group::admit`] after the frontend's routes are brought up to date: a request is routed by what the registry holds
/// when it is admitted, so one that arrives after an adapter id was re-published runs on the new release however loaded
/// the group is, while the requests already running keep the release they were admitted on (a job's identity is
/// captured at admission, and the engine lets an unloaded adapter drain).
fn admit_fresh<D: PagedDecoder>(group: &mut Group<'_, D>, inv: &Invocation, progress: &mut dyn FnMut(usize, Progress), refresh: &mut dyn FnMut(&mut D)) -> (usize, Option<ActionResult>) {
    if group.front.stale() {
        refresh(group.sched.decoder_mut());
    }
    group.admit(inv, progress)
}

/// The metric under which a scheduler-backed instance reports [`observation_json`]: one object a server's metrics
/// document carries per replica.
pub const SCHEDULER_METRIC: &str = "scheduler";

/// A scheduler's observation ([`model::serve::Scheduler::observe`]) as the `scheduler` object of a replica in a
/// server's metrics document (`brain.server.metrics`): its KV pool, sequences, admission with its back-off,
/// and throughput.
pub fn observation_json(o: &model::serve::SchedulerObservation) -> serde_json::Value {
    let b = &o.backoff;
    serde_json::json!({
        "kv": {
            "block_tokens": o.kv.block_tokens,
            "total_blocks": o.kv.total_blocks,
            "free_blocks": o.kv.free_blocks,
            "prefix_cached_blocks": o.kv.prefix_cached_blocks,
            "claimable_tokens": o.kv.claimable_tokens,
            "total_tokens": o.kv.total_tokens,
        },
        "sequences": {"running": o.running, "prefilling": o.prefilling, "waiting": o.waiting, "swapped": o.swapped},
        "admission": {
            "admitted_width": o.admitted_width,
            "max_width": o.max_width,
            "backoff": {
                "limited": b.limit.is_some(),
                "limit": b.limit,
                "failed_at_width": b.failed_at_width,
                "cause": b.cause.map(model::serve::PressureCause::slug),
                "last_device_oom_unix_ms": b.last_device_oom_unix_ms,
                "last_pool_dry_unix_ms": b.last_pool_dry_unix_ms,
                "calm_iterations": b.calm_iterations,
                "grows_after_iterations": b.grows_after_iterations,
                "next_limit": b.next_limit,
            },
        },
        "throughput": {
            "window_secs": model::serve::THROUGHPUT_WINDOW_SECS,
            "decode_tokens_per_s": o.decode_tokens_per_s,
            "prefill_tokens_per_s": o.prefill_tokens_per_s,
            "decoded_tokens": o.decoded_tokens,
            "prefilled_tokens": o.prefilled_tokens,
        },
    })
}

/// The prefix-cache and speculation metrics every scheduler-backed resident
/// reports through `Executor::stats().metrics`, and latent sparse attention's
/// (`lsa_*`) where the decoder reads sparsely.
pub fn scheduler_metrics<D: PagedDecoder>(sched: &Scheduler<D>) -> Vec<(String, serde_json::Value)> {
    let (hit, looked, cached) = sched.prefix_stats();
    let rate = if looked > 0 { hit as f64 / looked as f64 } else { 0.0 };
    let spec = sched.spec_stats();
    let accept = if spec.proposed > 0 { spec.accepted as f64 / spec.proposed as f64 } else { 0.0 };
    vec![
        ("kv_prefix_hit_rate".to_string(), serde_json::json!(rate)),
        ("kv_prefix_hit_tokens".to_string(), serde_json::json!(hit)),
        ("kv_prefix_lookup_tokens".to_string(), serde_json::json!(looked)),
        ("kv_prefix_cached_blocks".to_string(), serde_json::json!(cached)),
        ("kv_free_tokens".to_string(), serde_json::json!(sched.kv_pool().0)),
        ("kv_total_tokens".to_string(), serde_json::json!(sched.kv_pool().1)),
        ("running_sequences".to_string(), serde_json::json!(sched.running_len())),
        (residency::ADMITTED_WIDTH.to_string(), serde_json::json!(sched.admitted_width())),
        ("spec_verify_steps".to_string(), serde_json::json!(spec.verify_steps)),
        ("spec_mixed_verify_steps".to_string(), serde_json::json!(spec.mixed_verify_steps)),
        ("spec_plain_steps".to_string(), serde_json::json!(spec.plain_steps)),
        ("spec_gated_steps".to_string(), serde_json::json!(spec.gated_steps)),
        ("spec_rounds".to_string(), serde_json::json!(spec.rounds)),
        ("spec_proposed".to_string(), serde_json::json!(spec.proposed)),
        ("spec_accepted".to_string(), serde_json::json!(spec.accepted)),
        ("spec_accept_rate".to_string(), serde_json::json!(accept)),
        ("spec_tokens_per_round".to_string(), serde_json::json!(spec.tokens_per_round())),
        (SCHEDULER_METRIC.to_string(), observation_json(&sched.observe())),
    ]
    .into_iter()
    .chain(sched.sparse_attention_stats().into_iter().flat_map(|s| s.metrics()).map(|(k, v)| (k.to_string(), serde_json::json!(v))))
    .collect()
}

/// A residency [`Instance`] that serves one text family through the generic
/// scheduler: the instance every non-adapter LLM resident builds.
pub struct ScheduledInstance<D: PagedDecoder, F: Frontend> {
    pub front: F,
    pub sched: Scheduler<D>,
    /// How many requests may run in the scheduler at once (an open group
    /// admits late jobs up to this).
    capacity: usize,
    /// The last `run_batch` call's size, generated tokens and wall time.
    last: LastBatch,
}

/// What [`Instance::metrics`] reports about the last `run_batch` call: the
/// aggregate rate batching moves.
#[derive(Clone, Copy, Default)]
struct LastBatch {
    requests: usize,
    tokens: usize,
    seconds: f64,
}

impl<D: PagedDecoder, F: Frontend> ScheduledInstance<D, F> {
    /// `capacity` is the number of requests the scheduler runs at once (its
    /// `max_running`), the width of an open group.
    pub fn new(front: F, sched: Scheduler<D>, capacity: usize) -> Self {
        ScheduledInstance { front, sched, capacity, last: LastBatch::default() }
    }
}

impl<D: PagedDecoder + Send, F: Frontend + Send> Instance for ScheduledInstance<D, F> {
    fn run(&mut self, action: &str, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        self.run_batch(action, std::slice::from_ref(inv), &mut |_i, p| progress(p)).pop().unwrap()
    }

    fn run_batch(&mut self, action: &str, invs: &[Invocation], progress: &mut dyn FnMut(usize, Progress)) -> Vec<ActionResult> {
        if action == SCORE_ACTION {
            return score_batch_scheduled(&mut self.sched, &self.front, invs);
        }
        if action == COUNT_TOKENS_ACTION {
            return count_tokens_batch(&self.front, invs);
        }
        let started = std::time::Instant::now();
        let results = run_batch_scheduled(&mut self.sched, &self.front, invs, progress);
        let tokens = results.iter().filter_map(|r| r.as_ref().ok()).filter_map(|o| o.outputs.get("completion_tokens").and_then(|v| v.as_u64())).sum::<u64>() as usize;
        self.last = LastBatch { requests: invs.len(), tokens, seconds: started.elapsed().as_secs_f64() };
        results
    }

    fn run_open(&mut self, action: &str, invs: &[Invocation], progress: &mut dyn FnMut(usize, Progress), feed: &mut dyn JobFeed) -> bool {
        // A scoring or counting group is closed: it is answered by `run_batch`.
        if action == SCORE_ACTION || action == COUNT_TOKENS_ACTION {
            return false;
        }
        let started = std::time::Instant::now();
        let capacity = self.capacity;
        let mut counting = CountingFeed { inner: feed, requests: invs.len(), tokens: 0 };
        run_open_scheduled(&mut self.sched, &self.front, invs, capacity, progress, &mut counting, &mut |_| {});
        self.last = LastBatch { requests: counting.requests, tokens: counting.tokens, seconds: started.elapsed().as_secs_f64() };
        true
    }

    fn metrics(&self) -> Vec<(String, serde_json::Value)> {
        let mut m = scheduler_metrics(&self.sched);
        let l = self.last;
        let rate = if l.seconds > 0.0 { l.tokens as f64 / l.seconds } else { 0.0 };
        m.push(("last_batch_requests".to_string(), serde_json::json!(l.requests)));
        m.push(("last_batch_generated_tokens".to_string(), serde_json::json!(l.tokens)));
        m.push(("last_batch_seconds".to_string(), serde_json::json!(l.seconds)));
        m.push(("last_batch_tok_per_s".to_string(), serde_json::json!(rate)));
        m
    }
}

/// A [`JobFeed`] that also counts the group's jobs and generated tokens, for
/// the instance's last-batch metrics.
struct CountingFeed<'a> {
    inner: &'a mut dyn JobFeed,
    requests: usize,
    tokens: usize,
}

impl JobFeed for CountingFeed<'_> {
    fn take(&mut self, max: usize) -> Vec<Invocation> {
        let invs = self.inner.take(max);
        self.requests += invs.len();
        invs
    }
    fn finish(&mut self, index: usize, result: ActionResult) {
        if let Ok(o) = &result {
            self.tokens += o.outputs.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        }
        self.inner.finish(index, result);
    }
    fn close(&mut self) -> bool {
        self.inner.close()
    }
    fn screen(&mut self, check: &mut dyn FnMut(&Invocation) -> Option<String>) {
        self.inner.screen(check)
    }
    fn unscreened(&mut self) -> Vec<(u64, Invocation)> {
        self.inner.unscreened()
    }
    fn refuse(&mut self, ticket: u64, why: String) {
        self.inner.refuse(ticket, why)
    }
    fn publish(&mut self, metrics: Vec<(String, serde_json::Value)>) {
        self.inner.publish(metrics)
    }
}

/// Request parsing for a family with no adapters: a function from tokenizer and
/// invocation to a parsed request (a family's chat template flavour is chosen
/// inside it).
///
/// A boxed closure rather than a plain `fn` pointer because a model whose chat
/// format is a *compiled* artifact (a checkpoint's own Jinja template) has to
/// keep that artifact between requests; a bare function could only recompile
/// it per call.
pub type ParseFn = std::sync::Arc<dyn Fn(&QwenBpe, &Invocation) -> Result<ParsedRequest, String> + Send + Sync>;

/// The [`Frontend`] of a base-model-only family.
///
/// Rendering and tokenizing a prompt is host work the card would wait for if the serving thread did it (milliseconds
/// for a long prompt), so a request is built on the front end's own intake threads ([`Frontend::parse_in_background`]),
/// started on first use and ended when the front end is dropped; the scheduler keeps decoding meanwhile.
pub struct TextFrontend {
    build: std::sync::Arc<TextBuild>,
    stop: Vec<u32>,
    label: &'static str,
    /// The intake threads' queue; `None` when no thread could be started (requests are then built inline).
    intake: std::sync::OnceLock<Option<std::sync::mpsc::Sender<IntakeJob>>>,
}

/// What building a text request needs, shared with the intake threads.
struct TextBuild {
    tok: QwenBpe,
    parse: ParseFn,
}

/// Threads that build text requests: a long prompt's build does not hold up the short ones that arrive with it (one
/// thread made every request wait behind the slowest build), and more would only contend for the tokenizer's own
/// threads.
const INTAKE_THREADS: usize = 4;

/// A request for the intake threads and where its result goes.
type IntakeJob = (Invocation, std::sync::mpsc::Sender<Result<(ParsedRequest, Option<PromptEmbeds>), String>>);

impl TextFrontend {
    pub fn new(tok: QwenBpe, stop: Vec<u32>, label: &'static str, parse: ParseFn) -> TextFrontend {
        TextFrontend { build: std::sync::Arc::new(TextBuild { tok, parse }), stop, label, intake: std::sync::OnceLock::new() }
    }

    fn intake(&self) -> Option<&std::sync::mpsc::Sender<IntakeJob>> {
        self.intake
            .get_or_init(|| {
                let (tx, rx) = std::sync::mpsc::channel::<IntakeJob>();
                let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
                let mut started = 0;
                for i in 0..INTAKE_THREADS {
                    let (build, rx) = (self.build.clone(), rx.clone());
                    let spawned = std::thread::Builder::new().name(format!("{}-intake-{i}", self.label)).spawn(move || loop {
                        // One job at a time off the shared queue; the queue closes when the front end is dropped.
                        let Ok((inv, reply)) = rx.lock().unwrap_or_else(|e| e.into_inner()).recv() else { return };
                        // The scheduler may have dropped the receiver (the request was cancelled): nothing to deliver.
                        // A request that makes parsing panic fails alone: the thread lives on to
                        // build the next one, and the caller is answered instead of left waiting.
                        let parsed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (build.parse)(&build.tok, &inv)))
                            .unwrap_or_else(|_| Err("the request could not be read".to_string()));
                        let _ = reply.send(parsed.map(|req| (req, None)));
                    });
                    match spawned {
                        Ok(_) => started += 1,
                        Err(e) => residency::log::warn(&format!("{}: intake thread {i} did not start ({e})", self.label)),
                    }
                }
                if started == 0 {
                    residency::log::warn(&format!("{}: no intake thread; requests are built on the serving thread", self.label));
                    return None;
                }
                Some(tx)
            })
            .as_ref()
    }
}

impl Frontend for TextFrontend {
    fn tok(&self) -> &QwenBpe {
        &self.build.tok
    }
    fn stop(&self) -> &[u32] {
        &self.stop
    }
    fn label(&self) -> &str {
        self.label
    }
    fn parse(&self, inv: &Invocation) -> Result<ParsedRequest, String> {
        (self.build.parse)(&self.build.tok, inv)
    }
    fn parse_in_background(&self, inv: &Invocation) -> Option<Encoding> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.intake()?.send((inv.clone(), tx)).ok()?;
        Some(rx)
    }
}
