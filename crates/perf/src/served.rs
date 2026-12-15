// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring served models under the load a product puts on them, for
// its clients. If your team needs expertise in sizing and validating local model serving then you can procure our
// services by sending an email to info@swedishembedded.com.

//! **Measuring a running `brain serve` from outside**, over its OpenAI-compatible HTTP surface.
//!
//! The other scenarios of this crate drive an engine in process. This one is what a caller sees: the same requests
//! an agent runtime or an ingestion job sends, timed from the client, with the server's own per-request figures
//! (`brain.resources`) read from the reply when it reports them. Five workloads, one per served function:
//!
//! | workload | what is sent | what is reported |
//! |---|---|---|
//! | `chat` | N simultaneous streams of fixed-length generation | per-stream and aggregate tokens/s, prefill and decode cost |
//! | `toolcall` | turns with two tools offered, `auto` and forced | turn latency, whether each turn called the tool |
//! | `structured` | the same extraction with and without a `response_format` | decode cost per token of each, and their difference |
//! | `embed` | a fixed Swedish passage set, one per request, batched, and simultaneous | passages/s per form |
//! | `ocr` | page images from files given by the caller | pages/s per concurrency level |
//!
//! Every result is wrapped with its conditions ([`Conditions`]): the URL and model, the client's start and finish
//! time, and what the server said of itself (health, the model card with its placement). A figure the server did not
//! report is `null`, never `0`, and a request that did not answer counts as `failed` and never leaves a
//! denominator. A run in which no request answered is an error, not an empty result.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use brain_stats::latency::{r3, Dist};

/// The fixed passage set the `embed` workload sends: 64 Swedish sentences, one per line, in the order they are sent.
/// Committed so that two runs on two days measure the same input.
pub const PASSAGES: &str = include_str!("../passages/served-sv.txt");

/// The committed passages, in order.
pub fn passages() -> Vec<&'static str> {
    PASSAGES.lines().filter(|l| !l.trim().is_empty()).collect()
}

/// Requests a workload may have in flight at once: one OS thread each.
const MAX_CONCURRENCY: usize = 1024;

/// The server a run measures.
pub struct Client {
    agent: ureq::Agent,
    base: String,
    pub model: String,
    key: Option<String>,
}

/// One answered request.
pub struct Reply {
    pub body: Value,
    pub wall_ms: f64,
}

impl Reply {
    fn usage(&self, field: &str) -> Option<f64> {
        self.body.pointer(&format!("/usage/{field}")).and_then(Value::as_f64)
    }
    pub fn completion_tokens(&self) -> Option<f64> {
        self.usage("completion_tokens")
    }
    pub fn prompt_tokens(&self) -> Option<f64> {
        self.usage("prompt_tokens")
    }
    /// A per-request figure the server reported (`queue_ms`, `prefill_ms`, `decode_ms`, `compute_ms`).
    pub fn resource(&self, name: &str) -> Option<f64> {
        self.body.pointer(&format!("/brain/resources/{name}")).and_then(Value::as_f64)
    }
    /// Server decode time per generated token, when the server reported both.
    fn decode_ms_per_token(&self) -> Option<f64> {
        let tokens = self.completion_tokens().filter(|t| *t > 0.0)?;
        Some(self.resource("decode_ms")? / tokens)
    }
    fn message(&self) -> &Value {
        self.body.pointer("/choices/0/message").unwrap_or(&Value::Null)
    }
}

impl Client {
    /// `url` is the server's base (`http://host:port`), `key` the API key it requires, if any. `timeout` bounds every
    /// request: a wedged server fails the request instead of the run.
    pub fn new(url: &str, model: &str, key: Option<String>, timeout: Duration) -> Client {
        let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(timeout)).http_status_as_error(false).build().into();
        Client { agent, base: url.trim_end_matches('/').to_string(), model: model.to_string(), key }
    }

    fn call(&self, method: &str, path: &str, body: Option<&Value>) -> Result<Reply, String> {
        let url = format!("{}{path}", self.base);
        let started = Instant::now();
        let auth = self.key.as_ref().map(|k| format!("Bearer {k}"));
        let sent = match body {
            Some(body) => {
                let mut req = self.agent.post(&url).header("Content-Type", "application/json");
                if let Some(a) = &auth {
                    req = req.header("Authorization", a);
                }
                req.send(body.to_string())
            }
            None => {
                let mut req = self.agent.get(&url);
                if let Some(a) = &auth {
                    req = req.header("Authorization", a);
                }
                req.call()
            }
        };
        let mut resp = sent.map_err(|e| format!("{method} {url}: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp.body_mut().with_config().limit(256 << 20).read_to_string().map_err(|e| format!("{method} {url}: reading the reply: {e}"))?;
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        if !(200..300).contains(&status) {
            let shown: String = text.chars().take(300).collect();
            return Err(format!("{method} {url}: status {status}: {shown}"));
        }
        let body = serde_json::from_str(&text).map_err(|e| format!("{method} {url}: the reply is not JSON: {e}"))?;
        Ok(Reply { body, wall_ms })
    }

    fn get(&self, path: &str) -> Result<Value, String> {
        self.call("GET", path, None).map(|r| r.body)
    }

    fn post(&self, path: &str, body: &Value) -> Result<Reply, String> {
        self.call("POST", path, Some(body))
    }

    /// A chat completion with the run's model, `extra` merged over the base fields.
    fn chat(&self, messages: Value, extra: Value) -> Result<Reply, String> {
        let mut body = json!({ "model": self.model, "messages": messages, "temperature": 0 });
        merge(&mut body, extra);
        self.post("/v1/chat/completions", &body)
    }
}

fn merge(into: &mut Value, extra: Value) {
    if let (Some(into), Value::Object(extra)) = (into.as_object_mut(), extra) {
        into.extend(extra);
    }
}

/// What the run records about where and when it ran, and what the server said of itself.
pub struct Conditions {
    pub url: String,
    pub model: String,
    pub started_at: String,
    pub finished_at: String,
    pub server: Value,
}

impl Conditions {
    fn to_json(&self) -> Value {
        json!({
            "url": self.url, "model": self.model, "started_at": self.started_at, "finished_at": self.finished_at,
            "client": { "tool": "brain perf served", "version": env!("CARGO_PKG_VERSION") },
            "server": self.server,
        })
    }
}

/// UTC `YYYY-MM-DDTHH:MM:SSZ` for `t`.
pub fn rfc3339_utc(t: SystemTime) -> String {
    let secs = t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, rem) = ((secs / 86400) as i64, secs % 86400);
    // Civil date from days since 1970-01-01 (proleptic Gregorian).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// What the server says of itself after the run (the model is resident by then, so its card names the devices it
/// runs on). Each part is `{"unavailable": reason}` when it cannot be read: unrecorded conditions are not hidden.
fn server_conditions(client: &Client) -> Value {
    let part = |r: Result<Value, String>| r.unwrap_or_else(|e| json!({ "unavailable": e }));
    let card = client.get("/v1/models").map(|list| {
        list.get("data")
            .and_then(Value::as_array)
            .and_then(|cards| cards.iter().find(|c| c.get("id").and_then(Value::as_str) == Some(client.model.as_str())).cloned())
            .unwrap_or_else(|| json!({ "unavailable": "the model is not in the server's listing" }))
    });
    json!({ "health": part(client.get("/v1/health")), "model_card": part(card) })
}

/// What one workload sends, with its parameters.
pub enum Workload {
    Chat(Chat),
    ToolCall(ToolCall),
    Structured(Structured),
    Embed(Embed),
    Ocr(Ocr),
}

impl Workload {
    pub fn name(&self) -> &'static str {
        match self {
            Workload::Chat(_) => "chat",
            Workload::ToolCall(_) => "toolcall",
            Workload::Structured(_) => "structured",
            Workload::Embed(_) => "embed",
            Workload::Ocr(_) => "ocr",
        }
    }
}

/// Run `workload` and return `{workload, conditions, parameters, results}`.
pub fn run(client: &Client, workload: &Workload) -> Result<Value, String> {
    let started = SystemTime::now();
    let (parameters, results) = match workload {
        Workload::Chat(w) => w.measure(client)?,
        Workload::ToolCall(w) => w.measure(client)?,
        Workload::Structured(w) => w.measure(client)?,
        Workload::Embed(w) => w.measure(client)?,
        Workload::Ocr(w) => w.measure(client)?,
    };
    let conditions = Conditions { url: client.base.clone(), model: client.model.clone(), started_at: rfc3339_utc(started), finished_at: rfc3339_utc(SystemTime::now()), server: server_conditions(client) };
    Ok(json!({ "workload": workload.name(), "conditions": conditions.to_json(), "parameters": parameters, "results": results }))
}

// ---------------------------------------------------------------------------------------------- shared plumbing

/// Run `f(0..n)` on `n` threads at once, returning the answers in order and the wall time until the last finished.
fn fan_out<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> (Vec<T>, f64) {
    let started = Instant::now();
    let out = std::thread::scope(|s| {
        let handles: Vec<_> = (0..n).map(|i| s.spawn({ let f = &f; move || f(i) })).collect();
        handles.into_iter().map(|h| h.join().expect("a measurement thread panicked")).collect()
    });
    (out, started.elapsed().as_secs_f64() * 1000.0)
}

fn check_concurrency(n: usize) -> Result<(), String> {
    if n == 0 || n > MAX_CONCURRENCY {
        return Err(format!("a concurrency level is 1..={MAX_CONCURRENCY}, got {n}"));
    }
    Ok(())
}

/// The requests of one measured group: those that answered, and why the others did not.
struct Tally {
    ok: Vec<Reply>,
    errors: Vec<String>,
}

impl Tally {
    fn of(replies: Vec<Result<Reply, String>>) -> Tally {
        let mut t = Tally { ok: Vec::new(), errors: Vec::new() };
        for r in replies {
            match r {
                Ok(r) => t.ok.push(r),
                Err(e) => t.errors.push(e),
            }
        }
        t
    }
    fn requests(&self) -> usize {
        self.ok.len() + self.errors.len()
    }
    /// `requests`, `failed` and the first distinct reasons, the fields every result carries.
    fn counts(&self) -> Value {
        let mut reasons: Vec<&String> = Vec::new();
        for e in &self.errors {
            if reasons.len() < 3 && !reasons.contains(&e) {
                reasons.push(e);
            }
        }
        json!({ "requests": self.requests(), "failed": self.errors.len(), "errors": reasons })
    }
    fn figures(&self, f: impl Fn(&Reply) -> Option<f64>) -> Vec<f64> {
        self.ok.iter().filter_map(f).collect()
    }
}

/// Folds the groups of a run: it is an error when no request of any of them answered.
#[derive(Default)]
struct Answered {
    any: bool,
    first_error: Option<String>,
}

impl Answered {
    fn note(&mut self, t: &Tally) {
        self.any |= !t.ok.is_empty();
        if self.first_error.is_none() {
            self.first_error = t.errors.first().cloned();
        }
    }
    fn finish(self) -> Result<(), String> {
        if self.any {
            return Ok(());
        }
        Err(format!("no request was answered; first error: {}", self.first_error.unwrap_or_else(|| "none (nothing was sent)".into())))
    }
}

/// The median of `v`, or `null` when nothing was measured.
fn median(v: &[f64]) -> Value {
    json!(Dist::from_millis(v.to_vec()).percentile(0.5).map(r3))
}

fn dist(v: &[f64]) -> Value {
    Dist::from_millis(v.to_vec()).to_json()
}

/// `a - b` when both were measured.
fn difference(a: &Value, b: &Value) -> Value {
    json!(a.as_f64().zip(b.as_f64()).map(|(a, b)| r3(a - b)))
}

fn text_message(role: &str, text: &str) -> Value {
    json!({ "role": role, "content": text })
}

// ---------------------------------------------------------------------------------------------------------- chat

/// N simultaneous streams, each generating a fixed number of tokens past end-of-sequence, so every stream does the
/// same work however the model would have ended.
pub struct Chat {
    pub streams: Vec<usize>,
    pub max_tokens: usize,
    pub rounds: usize,
    pub prompt: String,
    /// Generate to the token budget past end-of-sequence, so every stream does the same work. A model that does not
    /// take the field refuses it; the run is then made with it off and says so.
    pub ignore_eos: bool,
}

pub const CHAT_PROMPT: &str = "Write a long, detailed essay about the history of embedded real-time operating systems.";

impl Chat {
    fn measure(&self, client: &Client) -> Result<(Value, Value), String> {
        self.streams.iter().try_for_each(|n| check_concurrency(*n))?;
        let request = || {
            client.chat(json!([text_message("user", &self.prompt)]), json!({ "max_tokens": self.max_tokens, "ignore_eos": self.ignore_eos }))
        };
        // One warm-up request builds whatever the first request of a model builds; it enters no statistic.
        let _ = request();
        let mut answered = Answered::default();
        let mut results = Vec::new();
        for &streams in &self.streams {
            let mut rates = Vec::new();
            let mut per_stream = Vec::new();
            let mut all = Tally { ok: Vec::new(), errors: Vec::new() };
            for _ in 0..self.rounds {
                let (replies, makespan_ms) = fan_out(streams, |_| request());
                let round = Tally::of(replies);
                let tokens: f64 = round.figures(Reply::completion_tokens).iter().sum();
                rates.push(tokens / (makespan_ms / 1000.0));
                per_stream.extend(round.ok.iter().filter_map(|r| r.completion_tokens().map(|t| t / (r.wall_ms / 1000.0))));
                all.ok.extend(round.ok);
                all.errors.extend(round.errors);
            }
            answered.note(&all);
            let mut entry = all.counts();
            entry["streams"] = json!(streams);
            entry["completion_tokens_median"] = median(&all.figures(Reply::completion_tokens));
            entry["prompt_tokens"] = median(&all.figures(Reply::prompt_tokens));
            entry["aggregate_tokens_per_s"] = median(&rates);
            entry["per_stream_tokens_per_s"] = dist(&per_stream);
            entry["request_ms"] = dist(&all.figures(|r| Some(r.wall_ms)));
            entry["prefill_ms"] = median(&all.figures(|r| r.resource("prefill_ms")));
            entry["decode_ms_per_token"] = median(&all.figures(Reply::decode_ms_per_token));
            results.push(entry);
        }
        answered.finish()?;
        let parameters = json!({ "streams": self.streams, "max_tokens": self.max_tokens, "rounds": self.rounds, "ignore_eos": self.ignore_eos, "temperature": 0, "prompt_chars": self.prompt.chars().count() });
        Ok((parameters, json!(results)))
    }
}

// -------------------------------------------------------------------------------------------------------- toolcall

/// Agent turns: a fixed question, two tools offered, once with the model free to choose and once forced to one.
pub struct ToolCall {
    pub turns: usize,
}

const TOOL_NAME: &str = "get_weather";

fn weather_tools() -> Value {
    json!([
        { "type": "function", "function": {
            "name": TOOL_NAME, "description": "Current weather for a city.",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" }, "unit": { "type": "string", "enum": ["c", "f"] } }, "required": ["city"] } } },
        { "type": "function", "function": {
            "name": "get_time", "description": "Current local time for a city.",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } } },
    ])
}

/// Whether the turn called [`TOOL_NAME`] with arguments that parse as a JSON object.
fn called_the_tool(reply: &Reply) -> bool {
    let call = reply.message().pointer("/tool_calls/0/function");
    let name = call.and_then(|c| c.get("name")).and_then(Value::as_str);
    let args = call.and_then(|c| c.get("arguments")).and_then(Value::as_str).and_then(|a| serde_json::from_str::<Value>(a).ok());
    name == Some(TOOL_NAME) && args.is_some_and(|a| a.is_object())
}

impl ToolCall {
    fn measure(&self, client: &Client) -> Result<(Value, Value), String> {
        let turn = |choice: &Value| {
            client.chat(
                json!([text_message("system", "You are a helpful assistant. Use the tools when they answer the question."), text_message("user", "What is the weather in Göteborg right now, in Celsius?")]),
                json!({ "tools": weather_tools(), "tool_choice": choice, "max_tokens": 128 }),
            )
        };
        let forced = json!({ "type": "function", "function": { "name": TOOL_NAME } });
        let mut answered = Answered::default();
        let mut results = Vec::new();
        for (label, choice) in [("auto", json!("auto")), ("forced", forced)] {
            let _ = turn(&choice);
            let tally = Tally::of((0..self.turns).map(|_| turn(&choice)).collect());
            answered.note(&tally);
            let mut entry = tally.counts();
            entry["tool_choice"] = json!(label);
            entry["turns"] = json!(self.turns);
            entry["called_expected_tool"] = json!(tally.ok.iter().filter(|r| called_the_tool(r)).count());
            entry["turn_ms"] = dist(&tally.figures(|r| Some(r.wall_ms)));
            entry["completion_tokens_median"] = median(&tally.figures(Reply::completion_tokens));
            entry["prompt_tokens"] = median(&tally.figures(Reply::prompt_tokens));
            entry["cached_prompt_tokens"] = median(&tally.figures(|r| r.usage("prompt_tokens_details/cached_tokens")));
            results.push(entry);
        }
        answered.finish()?;
        Ok((json!({ "turns": self.turns, "tools": [TOOL_NAME, "get_time"], "expected_tool": TOOL_NAME, "temperature": 0, "max_tokens": 128 }), json!(results)))
    }
}

// ------------------------------------------------------------------------------------------------------ structured

/// The cost a `response_format` adds to a decode step: the same extraction asked unconstrained and constrained.
pub struct Structured {
    pub runs: usize,
    pub max_tokens: usize,
    pub temperature: f64,
}

fn invoice_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "invoice_number": { "type": "string" },
            "supplier": { "type": "string" },
            "currency": { "type": "string" },
            "total": { "type": "number" },
            "lines": { "type": "array", "items": { "type": "object",
                "properties": { "description": { "type": "string" }, "quantity": { "type": "integer" }, "unit_price": { "type": "number" } },
                "required": ["description", "quantity", "unit_price"] } },
        },
        "required": ["invoice_number", "supplier", "currency", "total", "lines"],
        "additionalProperties": false,
    })
}

const INVOICE_TEXT: &str = "Faktura 2026-0417 från Nordisk Elteknik AB, Göteborg. 12 st reläkort à 245,50 SEK, 3 st \
    nätaggregat à 890,00 SEK, frakt 1 st à 129,00 SEK. Summa att betala: 5 745,00 SEK. Förfallodatum 2026-12-30.";

impl Structured {
    fn measure(&self, client: &Client) -> Result<(Value, Value), String> {
        let ask = |constrained: bool| {
            let mut extra = json!({ "max_tokens": self.max_tokens, "temperature": self.temperature });
            if constrained {
                merge(&mut extra, json!({ "response_format": { "type": "json_schema", "json_schema": { "name": "invoice", "strict": true, "schema": invoice_schema() } } }));
            }
            client.chat(
                json!([text_message("system", "Extract the invoice as JSON with fields invoice_number, supplier, currency, total and lines (description, quantity, unit_price)."), text_message("user", INVOICE_TEXT)]),
                extra,
            )
        };
        let mut answered = Answered::default();
        let mut results = Vec::new();
        for (label, constrained) in [("unconstrained", false), ("constrained", true)] {
            let _ = ask(constrained);
            let tally = Tally::of((0..self.runs).map(|_| ask(constrained)).collect());
            answered.note(&tally);
            let mut entry = tally.counts();
            entry["mode"] = json!(label);
            entry["parsed_as_json"] = json!(tally.ok.iter().filter(|r| r.message().get("content").and_then(Value::as_str).is_some_and(|c| serde_json::from_str::<Value>(c).is_ok())).count());
            entry["completion_tokens_median"] = median(&tally.figures(Reply::completion_tokens));
            entry["decode_ms_per_token"] = median(&tally.figures(Reply::decode_ms_per_token));
            entry["request_ms"] = dist(&tally.figures(|r| Some(r.wall_ms)));
            results.push(entry);
        }
        answered.finish()?;
        let cost = difference(&results[1]["decode_ms_per_token"], &results[0]["decode_ms_per_token"]);
        let parameters = json!({ "runs": self.runs, "max_tokens": self.max_tokens, "temperature": self.temperature, "schema": invoice_schema(), "input_chars": INVOICE_TEXT.chars().count(), "constraint_cost_ms_per_token": cost });
        Ok((parameters, json!(results)))
    }
}

// ---------------------------------------------------------------------------------------------------------- embed

/// What one pass over the passage set produced: each request's answer, and the pass's wall time in milliseconds.
type Pass = (Vec<Result<Reply, String>>, f64);

/// The embedder over the passage set: one passage per request in sequence, in batches, and all at once.
pub struct Embed {
    pub passages: Vec<String>,
    /// Where the passages came from, recorded as given.
    pub passage_set: String,
    pub batches: Vec<usize>,
    /// Simultaneous single-passage requests; `0` skips the form.
    pub concurrent: usize,
    /// Full passes over the set per form. The first pass of a form includes whatever the server builds for an input
    /// length it has not seen, so the headline rate is the median of the later passes when there are any.
    pub rounds: usize,
}

impl Embed {
    fn request(&self, client: &Client, inputs: &[String]) -> Result<Reply, String> {
        let reply = client.post("/v1/embeddings", &json!({ "model": client.model, "input": inputs }))?;
        let vectors = reply.body.get("data").and_then(Value::as_array).map_or(0, Vec::len);
        if vectors != inputs.len() {
            return Err(format!("the server returned {vectors} vectors for {} inputs", inputs.len()));
        }
        Ok(reply)
    }

    fn form(&self, label: &str, run: &dyn Fn(&[String]) -> Pass, answered: &mut Answered) -> Value {
        let mut passes = Vec::new();
        let mut all = Tally { ok: Vec::new(), errors: Vec::new() };
        for _ in 0..self.rounds {
            let (replies, ms) = run(&self.passages);
            let tally = Tally::of(replies);
            // A pass in which a request failed has no rate: the passages it lost were not embedded.
            passes.push(json!(tally.errors.is_empty().then(|| r3(self.passages.len() as f64 / (ms / 1000.0)))));
            all.ok.extend(tally.ok);
            all.errors.extend(tally.errors);
        }
        answered.note(&all);
        let later = if passes.len() > 1 { &passes[1..] } else { &passes[..] };
        let warm: Vec<f64> = later.iter().filter_map(Value::as_f64).collect();
        let mut entry = all.counts();
        entry["form"] = json!(label);
        entry["passages_per_s"] = median(&warm);
        entry["passages_per_s_by_pass"] = json!(passes);
        entry["prompt_tokens_per_pass"] = json!(all.figures(Reply::prompt_tokens).iter().sum::<f64>() / self.rounds.max(1) as f64);
        entry["request_ms"] = dist(&all.figures(|r| Some(r.wall_ms)));
        entry["server_compute_ms"] = median(&all.figures(|r| r.resource("compute_ms")));
        entry
    }

    fn measure(&self, client: &Client) -> Result<(Value, Value), String> {
        if self.passages.is_empty() {
            return Err("the passage set is empty".into());
        }
        self.batches.iter().try_for_each(|b| if *b == 0 { Err("a batch size is at least 1".to_string()) } else { Ok(()) })?;
        check_concurrency(self.concurrent.max(1))?;
        // Warm every input length once, one passage per request, so a form is not charged for the server's first
        // build of a length it has not seen.
        for p in &self.passages {
            let _ = self.request(client, std::slice::from_ref(p));
        }
        let timed = |f: &dyn Fn() -> Vec<Result<Reply, String>>| {
            let started = Instant::now();
            let replies = f();
            (replies, started.elapsed().as_secs_f64() * 1000.0)
        };
        let mut answered = Answered::default();
        let mut results = vec![self.form("sequential", &|set| timed(&|| set.iter().map(|p| self.request(client, std::slice::from_ref(p))).collect()), &mut answered)];
        for &size in &self.batches {
            results.push(self.form(&format!("batch {size}"), &|set| timed(&|| set.chunks(size).map(|c| self.request(client, c)).collect()), &mut answered));
        }
        if self.concurrent > 0 {
            let width = self.concurrent;
            let label = format!("simultaneous {width}");
            results.push(self.form(&label, &|set| {
                // `width` single-passage requests in flight at a time until the set is sent.
                let started = Instant::now();
                let mut replies = Vec::new();
                for wave in set.chunks(width) {
                    replies.extend(fan_out(wave.len(), |i| self.request(client, std::slice::from_ref(&wave[i]))).0);
                }
                (replies, started.elapsed().as_secs_f64() * 1000.0)
            }, &mut answered));
        }
        answered.finish()?;
        let chars: usize = self.passages.iter().map(|p| p.chars().count()).sum();
        let parameters = json!({ "passages": self.passages.len(), "passage_chars": chars, "passage_set": self.passage_set, "batch_sizes": self.batches, "concurrent": self.concurrent, "rounds": self.rounds });
        Ok((parameters, json!(results)))
    }
}

// ------------------------------------------------------------------------------------------------------------ ocr

/// Document pages read through the chat route as image parts, at each concurrency level.
pub struct Ocr {
    /// `(file name, bytes)` of each page image; requests cycle through them.
    pub pages: Vec<(String, Vec<u8>)>,
    pub requests: usize,
    pub concurrency: Vec<usize>,
    pub max_tokens: usize,
    pub prompt: String,
}

pub const OCR_PROMPT: &str = "Read all the text on this page.";

fn image_mime(name: &str) -> Result<&'static str, String> {
    match name.rsplit('.').next().map(str::to_ascii_lowercase).as_deref() {
        Some("png") => Ok("image/png"),
        Some("jpg" | "jpeg") => Ok("image/jpeg"),
        Some("ppm") => Ok("image/x-ppm"),
        _ => Err(format!("{name}: a page image is a .png, .jpg or .ppm file")),
    }
}

impl Ocr {
    fn measure(&self, client: &Client) -> Result<(Value, Value), String> {
        if self.pages.is_empty() || self.requests == 0 {
            return Err("ocr needs at least one page image and one request".into());
        }
        self.concurrency.iter().try_for_each(|n| check_concurrency(*n))?;
        let urls = self
            .pages
            .iter()
            .map(|(name, bytes)| Ok(format!("data:{};base64,{}", image_mime(name)?, data::base64::encode(bytes))))
            .collect::<Result<Vec<String>, String>>()?;
        let read = |i: usize| {
            client.chat(
                json!([{ "role": "user", "content": [{ "type": "text", "text": self.prompt }, { "type": "image_url", "image_url": { "url": urls[i % urls.len()] } }] }]),
                json!({ "max_tokens": self.max_tokens }),
            )
        };
        let mut answered = Answered::default();
        let mut results = Vec::new();
        for &level in &self.concurrency {
            // Requests go out `level` at a time until `requests` pages are read.
            let started = Instant::now();
            let mut replies = Vec::new();
            let mut sent = 0;
            while sent < self.requests {
                let wave = level.min(self.requests - sent);
                replies.extend(fan_out(wave, |i| read(sent + i)).0);
                sent += wave;
            }
            let seconds = started.elapsed().as_secs_f64();
            let tally = Tally::of(replies);
            answered.note(&tally);
            let mut entry = tally.counts();
            entry["concurrency"] = json!(level);
            entry["pages_per_s"] = json!(r3(tally.ok.len() as f64 / seconds));
            entry["seconds"] = json!(r3(seconds));
            entry["page_ms"] = dist(&tally.figures(|r| Some(r.wall_ms)));
            entry["completion_tokens_median"] = median(&tally.figures(Reply::completion_tokens));
            entry["prompt_tokens"] = median(&tally.figures(Reply::prompt_tokens));
            entry["prefill_ms"] = median(&tally.figures(|r| r.resource("prefill_ms")));
            entry["decode_ms_per_token"] = median(&tally.figures(Reply::decode_ms_per_token));
            entry["answer_chars_median"] = median(&tally.figures(|r| r.message().get("content").and_then(Value::as_str).map(|c| c.chars().count() as f64)));
            results.push(entry);
        }
        answered.finish()?;
        let pages: Vec<Value> = self.pages.iter().map(|(name, bytes)| json!({ "file": name, "bytes": bytes.len() })).collect();
        Ok((json!({ "pages": pages, "requests": self.requests, "concurrency": self.concurrency, "max_tokens": self.max_tokens, "prompt": self.prompt }), json!(results)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_committed_passage_set_is_the_fixed_sixty_four() {
        let set = passages();
        assert_eq!(set.len(), 64, "the embedder figures are comparable only over the same set");
        assert!(set.iter().all(|p| p.ends_with("ledningen.")), "every passage is a full sentence of the set");
        let mut unique = set.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), set.len(), "a repeated passage would be answered from a prefix cache, not measured");
    }

    #[test]
    fn timestamps_are_utc_rfc3339() {
        assert_eq!(rfc3339_utc(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        // 2024-02-29 is a leap day; 1_709_210_096 is 12:34:56 on it.
        assert_eq!(rfc3339_utc(UNIX_EPOCH + Duration::from_secs(1_709_210_096)), "2024-02-29T12:34:56Z");
        assert_eq!(rfc3339_utc(UNIX_EPOCH + Duration::from_secs(1_798_761_599)), "2026-12-31T23:59:59Z");
    }

    #[test]
    fn a_figure_nothing_measured_is_null_not_zero() {
        assert_eq!(median(&[]), Value::Null);
        assert_eq!(median(&[3.0, 1.0, 2.0]), json!(2.0));
        assert_eq!(difference(&Value::Null, &json!(1.0)), Value::Null);
        assert_eq!(difference(&json!(3.5), &json!(1.0)), json!(2.5));
    }

    #[test]
    fn a_run_in_which_nothing_answered_is_an_error() {
        let mut answered = Answered::default();
        answered.note(&Tally::of(vec![Err("status 503".to_string())]));
        let e = answered.finish().unwrap_err();
        assert!(e.contains("status 503"), "{e}");
    }

    #[test]
    fn a_page_image_must_have_a_type_the_server_decodes() {
        assert_eq!(image_mime("page.PNG"), Ok("image/png"));
        assert!(image_mime("page.tiff").is_err());
    }
}
