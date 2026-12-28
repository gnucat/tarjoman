//! Any OpenAI-compatible server: Ollama, LM Studio, vLLM, 9Router, …
//!
//! Ports `OpenAICompatEngine` (`kaman_core.py` L3124–3641): `__init__`,
//! `_has_chat_capability`, `_discover_model`, `_post`, `_extract_content`,
//! `generate`, `_checked_text`, `_finish_of`, `_post_stream` and `test`.
//!
//! ## Streaming first (3.4.19)
//!
//! The engine asks for `"stream": true` before anything else, so tokens are
//! shown as they arrive and a dead upstream route ends with a clear error at a
//! known cap instead of hanging for 600s × 4 attempts. Three budgets bound a
//! stream ([`StreamCaps`]):
//!
//! - **first content** — how long the *first* token may take. Generous,
//!   because a slow local model is allowed to think: the 3.4.17 baseline took
//!   453s in total and the 3.4.19 probe saw the first byte 240s late.
//! - **stall** — how long a *gap between tokens* may be once the stream has
//!   started. Silence past this means the upstream route is stuck.
//! - **total** — a hard ceiling on the whole stream.
//!
//! A server that rejects `stream` or `response_format` is walked down a
//! ladder: the offending field is dropped from the variant and the request is
//! repeated, and only after every streaming variant is rejected does the
//! engine fall back to one plain, non-streaming request.
//!
//! ## The reader thread
//!
//! Python read the SSE body in a daemon thread and pushed lines into a
//! `queue.Queue`; the main loop polled it with `get(timeout=…)` so it could
//! enforce the budgets and `should_continue` while the socket sat idle. This
//! is the same shape over `std::sync::mpsc`: [`read_stream`] runs on its own
//! thread and sends [`StreamEvent`]s, while
//! [`OpenAiCompatEngine::post_stream`] owns the budget arithmetic. When the
//! caller gives up, the reader is abandoned mid-read — exactly like Python's
//! daemon thread.
//!
//! ## Approximations
//!
//! - **`urllib`'s socket timeout vs `reqwest`'s.** `urllib`'s `timeout` is a
//!   per-operation socket timeout; `reqwest`'s `RequestBuilder::timeout`
//!   bounds the send/headers wait and *each* subsequent read separately,
//!   which is the same semantics. The one difference is the non-streaming
//!   path, where the whole body read is a single window rather than one per
//!   read.
//! - **Two Python errors, one variant.** `_UpstreamStreamError` (an upstream
//!   failure reported inside the stream) and `ValueError` (a body that is not
//!   JSON) both become [`StreamOutcome::BadStream`]: the ladder retries either
//!   the same way and never shows the payload.
//! - **A reader failure Python re-raised raw.** A read error that was neither
//!   a timeout nor a refusal reached `generate`'s bare `except OSError` and
//!   was retried; here it becomes the same retryable [`StreamOutcome::BadStream`].
//!   The stall message reports the budget that actually elapsed, where Python's
//!   reader path printed the `STREAM_STALL_SEC` class constant even when the
//!   first-content cap was the one in force.
//! - **Trimming.** Python only `rstrip("/")`-ed the base URL and kept the
//!   model string verbatim; here both are trimmed, so a whitespace-only model
//!   name triggers discovery instead of being sent as-is.
//! - **The stream budgets are a field**, not class constants, so a caller can
//!   tighten them with [`OpenAiCompatEngine::set_stream_caps`]. The defaults
//!   match Python's.

use std::any::Any;
use std::io::BufRead as _;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use reqwest::header::CONTENT_TYPE;
use serde_json::{json, Value};

use crate::config::Provider;
use crate::error::{Error, Result};
use crate::i18n::{msg, msg_fmt, server_http_message};
use crate::jsonutil::{loads_first_json, parse_json_response};

use super::{
    cost::base64_standard, is_connection_refused, is_loopback_url, url, Engine, EngineBase,
    RETRY_DELAY_SEC,
};

/// The default request timeout, in seconds — Python's `_post(…, timeout=600)`.
pub const REQUEST_TIMEOUT_SEC: u64 = 600;

/// The connection test's cap, in seconds — Python's `min(timeout, 30)`.
pub const TEST_TIMEOUT_SEC: u64 = 30;

/// The `/models` catalogue fetch, in seconds — Python's `_open_read_cancellable(req, 20)`.
pub const MODEL_LIST_TIMEOUT_SEC: u64 = 20;

/// 3.4.19: how long the first token may take.
pub const STREAM_FIRST_CONTENT_SEC: u64 = 480;

/// 3.4.19: how long a gap between tokens may be once the stream has started.
pub const STREAM_STALL_SEC: u64 = 90;

/// 3.4.19: the hard ceiling on one whole stream.
pub const STREAM_TOTAL_CAP_SEC: u64 = 1500;

/// The connection test's first-content cap, in seconds.
pub const TEST_STREAM_FIRST_CONTENT_SEC: u64 = 30;

/// The connection test's total cap, in seconds.
pub const TEST_STREAM_TOTAL_CAP_SEC: u64 = 45;

/// 3.5.8: the loopback pre-probe. A stopped local server leaves loopback
/// connections hanging until the socket timeout (no RST arrives), so the test
/// spends at most this long discovering that nothing is listening.
pub const PROBE_CONNECT: Duration = Duration::from_millis(1500);

/// The minimum gap between `on_delta` snapshots — Python's `0.8`.
pub const DELTA_EMIT: Duration = Duration::from_millis(800);

/// How often the streaming loop wakes to re-check the budgets and cancel,
/// matching Python's `min(0.2, remaining)`.
pub const STREAM_POLL: Duration = Duration::from_millis(200);

/// The three stream budgets, as Python's class constants.
///
/// They are a field on the engine rather than constants so the connection
/// test, a slow profile or a unit test can tighten them; [`Default`] is the
/// shipped set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamCaps {
    /// How long the first token may take.
    pub first_content: Duration,
    /// How long a gap between tokens may be once the stream has started.
    pub stall: Duration,
    /// The hard ceiling on one whole stream.
    pub total: Duration,
}

impl Default for StreamCaps {
    fn default() -> Self {
        StreamCaps {
            first_content: Duration::from_secs(STREAM_FIRST_CONTENT_SEC),
            stall: Duration::from_secs(STREAM_STALL_SEC),
            total: Duration::from_secs(STREAM_TOTAL_CAP_SEC),
        }
    }
}

/// The connection test's budgets: Python's `30 if test_mode else …`.
fn test_caps() -> StreamCaps {
    StreamCaps {
        first_content: Duration::from_secs(TEST_STREAM_FIRST_CONTENT_SEC),
        stall: Duration::from_secs(TEST_STREAM_FIRST_CONTENT_SEC),
        total: Duration::from_secs(TEST_STREAM_TOTAL_CAP_SEC),
    }
}

/// Any server that speaks the OpenAI chat-completions shape.
#[derive(Debug)]
pub struct OpenAiCompatEngine {
    base: EngineBase,
    base_url: String,
    api_key: String,
    /// The model the user chose, or the one [`OpenAiCompatEngine::discover_model`]
    /// picked from the server's catalog. Empty until then.
    model: String,
    temperature: f64,
    proxy_url: String,
    stream_caps: StreamCaps,
    client: reqwest::blocking::Client,
}

/// What one non-streaming POST produced, before the retry ladder decides.
///
/// Unlike the streaming path, a non-2xx body is *not* carried here: Python's
/// `_post` read `exc.body` but only branched on `exc.code`, and the
/// `response_format` / `HTTP 400` substring check the plain fallback makes is
/// done on the rendered message instead.
#[derive(Debug)]
enum PostOutcome {
    /// A 2xx reply, already parsed.
    Json(Value),
    /// A non-2xx status.
    Status(u16),
    /// No HTTP response at all: a transport failure that was not a timeout.
    Transport(reqwest::Error),
    /// The request timed out.
    TimedOut,
    /// A 2xx reply whose body is not JSON.
    BadBody,
}

/// What one streaming POST produced.
///
/// The status and the reply are kept apart from [`Error`] so
/// [`OpenAiCompatEngine::generate`] can apply Python's fallback ladder — which
/// reads `exc.code` *and* `exc.body` — rather than whatever the mapping
/// happened to build.
///
/// There is deliberately no transport variant: the reader thread runs on its
/// own, so a pre-response failure arrives as
/// [`StreamEvent::Ended`]`(`[`ReaderEnd`]`)` and is turned into
/// [`StreamOutcome::Final`] (a refusal) or [`StreamOutcome::BadStream`] (any
/// other read failure) there.
#[derive(Debug)]
enum StreamOutcome {
    /// The assembled reply and its `finish_reason`.
    Reply(String, Option<String>),
    /// A non-2xx status and the first 500 characters of its body.
    Status(u16, String),
    /// The stream broke: an upstream error reported inside it, or a body that
    /// is not JSON.
    BadStream,
    /// A final error — a budget ran out, or the server is not listening.
    Final(Error),
}

/// The last streaming failure, for the message the ladder ends on.
///
/// A refused connection is not one of these: `post_stream` turns it into a
/// final `server_connect_failed` error, which the ladder returns as-is.
#[derive(Debug, Clone, Copy)]
enum LastStreamError {
    Status(u16),
    BadStream,
}

/// One thing the reader thread hands the streaming loop.
#[derive(Debug)]
enum StreamEvent {
    /// A raw SSE line, newline included.
    Line(String),
    /// A non-2xx status, with the body Python truncated to 500 characters.
    Status(u16, String),
    /// A whole non-SSE body (the server ignored `stream`).
    Plain(String),
    /// The reader finished: cleanly, by timeout, by refusal, or otherwise.
    Ended(ReaderEnd),
}

/// Why the reader thread stopped.
#[derive(Debug)]
enum ReaderEnd {
    /// The body ended.
    Eof,
    /// The socket read timed out.
    TimedOut,
    /// The connection was refused.
    Refused,
    /// Any other read failure.
    Other,
}

impl OpenAiCompatEngine {
    /// `OpenAICompatEngine(base_url, api_key, model, temperature=0.1,
    /// proxy_url="")`.
    ///
    /// A blank `base_url` is the Ollama loopback, a blank `api_key` is the
    /// placeholder local servers expect, and a blank `model` stays blank
    /// until [`OpenAiCompatEngine::discover_model`] fills it in. A loopback
    /// `base_url` disables the environment proxy (see
    /// [`EngineBase::build_client`]); an explicit `proxy_url` overrides both.
    pub fn new(
        base_url: &str,
        api_key: &str,
        model: &str,
        temperature: f64,
        proxy_url: &str,
    ) -> Result<Self> {
        let base_url = {
            let stripped = EngineBase::strip_trailing_slashes(base_url);
            if stripped.is_empty() {
                crate::config::OPENAI_LOOPBACK_BASE_URL.to_string()
            } else {
                stripped
            }
        };
        let api_key = if api_key.trim().is_empty() {
            "not-needed".to_string()
        } else {
            api_key.trim().to_string()
        };
        let client = EngineBase::new(Provider::OpenAi).build_client(proxy_url, &base_url)?;
        Ok(OpenAiCompatEngine {
            base: EngineBase::new(Provider::OpenAi),
            base_url,
            api_key,
            model: model.trim().to_string(),
            temperature,
            proxy_url: proxy_url.trim().to_string(),
            stream_caps: StreamCaps::default(),
            client,
        })
    }

    pub fn base(&self) -> &EngineBase {
        &self.base
    }

    pub fn base_mut(&mut self) -> &mut EngineBase {
        &mut self.base
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn api_key(&self) -> &str {
        &self.api_key
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn proxy_url(&self) -> &str {
        &self.proxy_url
    }

    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    /// Tighten the stream budgets. The connection test and the tests use this
    /// to keep a stalled stream from costing minutes.
    pub fn set_stream_caps(&mut self, caps: StreamCaps) {
        self.stream_caps = caps;
    }

    /// The budgets in force: the test's when `test_mode` is on.
    fn stream_caps(&self) -> StreamCaps {
        if self.base.test_mode() {
            test_caps()
        } else {
            self.stream_caps
        }
    }

    /// `{base}/chat/completions`.
    fn chat_url(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    /// `_discover_model()`: pick a model when the user did not.
    ///
    /// The first *explicitly* chat-capable model wins when the catalog carries
    /// capability metadata. A catalog with no capability metadata at all — the
    /// norm for Ollama and LM Studio — keeps the historical behaviour and
    /// takes the first advertised model.
    fn discover_model(&mut self) -> Result<()> {
        if !self.model.is_empty() {
            return Ok(());
        }
        let url = format!("{}/models", self.base_url);
        let client = self.client.clone();
        let api_key = self.api_key.clone();
        let listed = url.clone();
        let payload = match self.base.run_cancellable(None, move || {
            let response = client
                .get(&listed)
                .header("Authorization", format!("Bearer {api_key}"))
                .timeout(Duration::from_secs(MODEL_LIST_TIMEOUT_SEC))
                .send()
                // The catalogue error is replaced by the three-line message
                // below, so only its shape matters here.
                .map_err(|err| Error::msg(err.to_string()))?;
            let text = response.text().unwrap_or_default();
            loads_first_json(&text)
        }) {
            Ok(value) => value,
            Err(err) if err.is_cancelled() => return Err(err),
            Err(_) => {
                return Err(Error::msg(format!(
                    "{}\n{}\n{}",
                    msg("model_not_set"),
                    msg("model_empty"),
                    msg("model_list_failed")
                )));
            }
        };

        // `payload.get("data")`, falling back to `payload.get("models")` when
        // the first is missing or falsy, and to nothing when it is not a list.
        let items: Vec<Value> = match payload.as_object() {
            None => Vec::new(),
            Some(fields) => {
                let source = if is_falsy(fields.get("data")) {
                    fields.get("models")
                } else {
                    fields.get("data")
                };
                match source.and_then(Value::as_array) {
                    Some(items) => items.clone(),
                    None => Vec::new(),
                }
            }
        };

        let mut has_model_id = false;
        let mut first_candidate = String::new();
        let mut metadata_seen = false;
        for item in &items {
            if let Some(text) = item.as_str() {
                let text = text.trim();
                if !text.is_empty() {
                    has_model_id = true;
                    if first_candidate.is_empty() {
                        first_candidate = text.to_string();
                    }
                }
                continue;
            }
            let Some(fields) = item.as_object() else {
                continue;
            };
            if fields.contains_key("capabilities") || fields.contains_key("supported_endpoints") {
                metadata_seen = true;
            }
            // `item.get("id") or item.get("name")`: a falsy `id` falls through.
            let candidate = if is_falsy(fields.get("id")) {
                fields.get("name")
            } else {
                fields.get("id")
            };
            let Some(candidate) = candidate.and_then(Value::as_str) else {
                continue;
            };
            let candidate = candidate.trim();
            if candidate.is_empty() {
                continue;
            }
            has_model_id = true;
            if first_candidate.is_empty() {
                first_candidate = candidate.to_string();
            }
            if has_chat_capability(item) {
                self.model = candidate.to_string();
                return Ok(());
            }
        }

        if has_model_id && !metadata_seen {
            // No entry carries any capability metadata (the norm for local
            // servers): preserve the pre-existing first-model behaviour.
            self.model = first_candidate;
            return Ok(());
        }
        if has_model_id {
            return Err(Error::msg(msg("model_chat_not_identified")));
        }
        Err(Error::msg(format!(
            "{}\n{}",
            msg("model_not_set"),
            msg_fmt("model_none_returned", &[("url", &url)])
        )))
    }

    /// `_post(payload, timeout=600)`: one plain request with the retry ladder.
    ///
    /// Python's ladder: 500/502/503 back off `5s → 10s → 20s` while attempts
    /// remain; 429 is final as quota; a **timeout is final** — resending an
    /// already-stalled 600s request only multiplies the wait (3.4.19); a
    /// refused connection is final too, since retrying only made the
    /// connection test take 46s; a broken body retries like a transport error.
    fn post(&mut self, payload: &Value) -> Result<Value> {
        let url = self.chat_url();
        let timeout = if self.base.test_mode() {
            Duration::from_secs(TEST_TIMEOUT_SEC)
        } else {
            Duration::from_secs(REQUEST_TIMEOUT_SEC)
        };
        let max_attempts = self.base.max_attempts();
        let mut delay = RETRY_DELAY_SEC;

        for attempt in 0..max_attempts {
            self.base.check_cancel()?;
            self.base.note_request();

            let body = payload.clone();
            let client = self.client.clone();
            let api_key = self.api_key.clone();
            let request_url = url.clone();
            let outcome = self.base.run_cancellable(None, move || {
                let response = client
                    .post(&request_url)
                    .header("Content-Type", "application/json")
                    .header("Authorization", format!("Bearer {api_key}"))
                    .json(&body)
                    .timeout(timeout)
                    .send();
                let response = match response {
                    Ok(response) => response,
                    Err(err) => return Ok(transport_outcome(err)),
                };
                let status = response.status().as_u16();
                // A body that cannot be read is an empty one, exactly like
                // Python's `except Exception: pass` around `exc.read()`.
                let text = response.text().unwrap_or_default();
                if !(200..300).contains(&status) {
                    return Ok(PostOutcome::Status(status));
                }
                Ok(match loads_first_json(&text) {
                    Ok(value) => PostOutcome::Json(value),
                    Err(_) => PostOutcome::BadBody,
                })
            });
            let outcome = match outcome {
                Ok(outcome) => outcome,
                Err(err) => return Err(err),
            };

            match outcome {
                PostOutcome::Json(value) => return Ok(value),
                PostOutcome::Status(code) => {
                    if code == 429 {
                        return Err(Error::quota(msg("server_quota")));
                    }
                    if matches!(code, 500 | 502 | 503) && attempt + 1 < max_attempts {
                        self.base.sleep_cancellable(delay)?;
                        delay *= 2;
                        continue;
                    }
                    return Err(Error::msg(server_http_message(code as i64)));
                }
                PostOutcome::TimedOut => return Err(Error::msg(msg("server_timeout"))),
                PostOutcome::Transport(err) => {
                    if is_connection_refused(&err) {
                        return Err(Error::msg(msg("server_connect_failed")));
                    }
                    if attempt + 1 < max_attempts {
                        self.base.sleep_cancellable(delay)?;
                        delay *= 2;
                        continue;
                    }
                    return Err(Error::msg(msg("server_connect_failed")));
                }
                PostOutcome::BadBody => {
                    if attempt + 1 < max_attempts {
                        self.base.sleep_cancellable(delay)?;
                        delay *= 2;
                        continue;
                    }
                    return Err(Error::msg(msg("server_error")));
                }
            }
        }
        Err(Error::msg(msg("server_error")))
    }

    /// The chat payload: model, messages, temperature — plus the image part
    /// when the route is a vision one.
    fn request_payload(
        &self,
        prompt: &str,
        system: Option<&str>,
        image_png: Option<&[u8]>,
    ) -> Value {
        let content = match image_png.filter(|bytes| !bytes.is_empty()) {
            Some(bytes) => json!([
                { "type": "text", "text": prompt },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:image/png;base64,{}", base64_standard(bytes)),
                    },
                },
            ]),
            None => json!(prompt),
        };

        let mut messages: Vec<Value> = Vec::new();
        if let Some(system) = system.filter(|system| !system.is_empty()) {
            messages.push(json!({ "role": "system", "content": system }));
        }
        messages.push(json!({ "role": "user", "content": content }));

        json!({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        })
    }

    /// The streaming variants, most demanding first: the JSON-forcing one and
    /// then plain streaming. A server that rejects a field costs that variant
    /// and the next one is tried.
    fn stream_variants(&self, payload: &Value, json_mode: bool) -> Vec<Value> {
        let mut variants = Vec::new();
        if json_mode {
            variants.push(with_extra(
                payload,
                &json!({
                    "stream": true,
                    "response_format": { "type": "json_object" },
                }),
            ));
        }
        variants.push(with_extra(payload, &json!({ "stream": true })));
        variants
    }

    /// `_post_stream(payload, on_delta)`: one streaming POST.
    ///
    /// HTTP failures come back as [`StreamOutcome::Status`] so `generate` can
    /// decide about the fallback ladder; a budget running out is a final
    /// error, never retried.
    fn post_stream<'cb>(
        &mut self,
        payload: &Value,
        mut on_delta: Option<&mut (dyn FnMut(&str) + 'cb)>,
    ) -> Result<StreamOutcome> {
        let caps = self.stream_caps();
        let url = self.chat_url();
        self.base.note_request();

        let request_body = payload.clone();
        let client = self.client.clone();
        let api_key = self.api_key.clone();
        let reader_url = url.clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            read_stream(&client, &reader_url, &api_key, &request_body, caps, sender);
        });

        let mut parts: Vec<String> = Vec::new();
        let mut finish: Option<String> = None;
        let started = Instant::now();
        let mut last_data = Instant::now();
        // `None` means "emit now", which is what Python's `last_emit = 0.0`
        // gave the very first delta.
        let mut last_emit: Option<Instant> = None;
        let mut outcome: Option<StreamOutcome> = None;

        loop {
            self.base.check_cancel()?;
            if started.elapsed() > caps.total {
                outcome = Some(StreamOutcome::Final(Error::msg(msg("server_timeout"))));
                break;
            }
            let budget = if parts.is_empty() {
                caps.first_content
            } else {
                caps.stall
            };
            let wait = budget.saturating_sub(last_data.elapsed()).min(STREAM_POLL);
            if wait.is_zero() {
                outcome = Some(StreamOutcome::Final(stall_error(budget)));
                break;
            }
            match receiver.recv_timeout(wait) {
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                // The reader always sends an `Ended` before the sender drops,
                // so a disconnect can only mean it panicked.
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    outcome = Some(StreamOutcome::BadStream);
                    break;
                }
                Ok(StreamEvent::Ended(ReaderEnd::Eof)) => break,
                Ok(StreamEvent::Ended(ReaderEnd::TimedOut)) => {
                    outcome = Some(StreamOutcome::Final(stall_error(budget)));
                    break;
                }
                Ok(StreamEvent::Ended(ReaderEnd::Refused)) => {
                    outcome = Some(StreamOutcome::Final(Error::msg(msg(
                        "server_connect_failed",
                    ))));
                    break;
                }
                Ok(StreamEvent::Ended(ReaderEnd::Other)) => {
                    outcome = Some(StreamOutcome::BadStream);
                    break;
                }
                Ok(StreamEvent::Status(code, body)) => {
                    outcome = Some(StreamOutcome::Status(code, body));
                    break;
                }
                Ok(StreamEvent::Plain(text)) => {
                    // The server ignored `stream` and answered with one JSON
                    // document; read it the way the plain path would.
                    outcome = Some(match loads_first_json(&text) {
                        Ok(parsed) => StreamOutcome::Reply(
                            extract_content(&parsed).unwrap_or_default(),
                            finish_of(&parsed),
                        ),
                        Err(_) => StreamOutcome::BadStream,
                    });
                    break;
                }
                Ok(StreamEvent::Line(line)) => {
                    last_data = Instant::now();
                    let Some(rest) = line.trim().strip_prefix("data:") else {
                        continue;
                    };
                    let data = rest.trim();
                    if data == "[DONE]" {
                        break;
                    }
                    let Ok(chunk) = serde_json::from_str::<Value>(data) else {
                        continue;
                    };
                    if !is_falsy(chunk.as_object().and_then(|fields| fields.get("error"))) {
                        // An upstream failure reported mid-stream is
                        // transient, like a dropped connection.
                        outcome = Some(StreamOutcome::BadStream);
                        break;
                    }
                    let Some(choice) = chunk
                        .get("choices")
                        .and_then(Value::as_array)
                        .and_then(|choices| choices.first())
                    else {
                        continue;
                    };
                    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                        if !reason.is_empty() {
                            finish = Some(reason.to_string());
                        }
                    }
                    collect_delta(
                        choice.get("delta").and_then(|delta| delta.get("content")),
                        &mut parts,
                    );
                    let due = match last_emit {
                        None => true,
                        Some(at) => at.elapsed() >= DELTA_EMIT,
                    };
                    if due {
                        last_emit = Some(Instant::now());
                        if let Some(callback) = on_delta.as_deref_mut() {
                            callback(&parts.concat());
                        }
                    }
                }
            }
        }

        Ok(outcome
            .unwrap_or_else(|| StreamOutcome::Reply(parts.concat().trim().to_string(), finish)))
    }
}

impl Engine for OpenAiCompatEngine {
    fn base(&self) -> &EngineBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut EngineBase {
        &mut self.base
    }

    fn provider(&self) -> Provider {
        Provider::OpenAi
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }

    /// `OpenAICompatEngine.generate` (L3307–3424): model discovery, then the
    /// streaming ladder, then the plain fallback.
    fn generate(
        &mut self,
        prompt: &str,
        system: Option<&str>,
        image_png: Option<&[u8]>,
        json_mode: bool,
        mut on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<String> {
        self.discover_model()?;

        let mut payload = self.request_payload(prompt, system, image_png);
        let mut variants = self.stream_variants(&payload, json_mode);
        let max_attempts = self.base.max_attempts();
        let mut delay = RETRY_DELAY_SEC;
        let mut last_error: Option<LastStreamError> = None;

        for attempt in 0..max_attempts {
            self.base.check_cancel()?;
            let mut rejected_all = true;
            for variant in variants.clone() {
                let callback = on_delta.as_deref_mut();
                let outcome = self.post_stream(&variant, callback)?;
                match outcome {
                    StreamOutcome::Reply(text, finish) => {
                        return checked_text(Some(text.as_str()), finish.as_deref());
                    }
                    StreamOutcome::Status(code, body) => {
                        last_error = Some(LastStreamError::Status(code));
                        let folded = body.to_lowercase();
                        if matches!(code, 400 | 422)
                            && (folded.contains("response_format") || folded.contains("stream"))
                        {
                            // This server does not take that field: drop it
                            // from the variant and try the next one.
                            if let Some(index) = variants.iter().position(|kept| *kept == variant) {
                                variants.remove(index);
                            }
                            continue;
                        }
                        rejected_all = false;
                        if code == 429 {
                            return Err(Error::quota(msg("server_quota")));
                        }
                        if matches!(code, 500 | 502 | 503) && attempt + 1 < max_attempts {
                            break;
                        }
                        return Err(Error::msg(server_http_message(code as i64)));
                    }
                    StreamOutcome::Final(err) => return Err(err),
                    StreamOutcome::BadStream => {
                        last_error = Some(LastStreamError::BadStream);
                        rejected_all = false;
                        break;
                    }
                }
            }
            if rejected_all {
                // Every variant was rejected for a field it does not accept;
                // there is nothing left to stream.
                break;
            }
            if attempt + 1 < max_attempts {
                self.base.sleep_cancellable(delay)?;
                delay *= 2;
                continue;
            }
            return Err(match last_error {
                Some(LastStreamError::Status(code)) => Error::msg(server_http_message(code as i64)),
                Some(LastStreamError::BadStream) | None => Error::msg(msg("server_error")),
            });
        }

        // 3.6.6: in connection-test mode the plain path does not start a
        // ladder of its own after a streaming failure — the same error comes
        // back right here.
        if self.base.test_mode() {
            return Err(match last_error {
                Some(LastStreamError::Status(code)) => Error::msg(server_http_message(code as i64)),
                Some(LastStreamError::BadStream) | None => Error::msg(msg("server_error")),
            });
        }

        // The server refused to stream at all: one plain request instead.
        let value = if json_mode {
            if let Some(fields) = payload.as_object_mut() {
                fields.insert("response_format".into(), json!({ "type": "json_object" }));
            }
            let structured = self.post(&payload);
            match structured {
                Ok(value) => value,
                Err(err) => {
                    // Some servers do not accept `response_format`; retry
                    // once without it when the complaint names that field —
                    // or is a bare 400/422, which is how it usually arrives.
                    let text = err.message();
                    if text.contains("response_format")
                        || text.contains("HTTP 400")
                        || text.contains("HTTP 422")
                    {
                        let mut bare = payload.clone();
                        if let Some(fields) = bare.as_object_mut() {
                            fields.remove("response_format");
                        }
                        self.post(&bare)?
                    } else {
                        return Err(err);
                    }
                }
            }
        } else {
            self.post(&payload)?
        };

        checked_text(
            extract_content(&value).as_deref(),
            finish_of(&value).as_deref(),
        )
    }

    /// `OpenAICompatEngine.test` (L3600–3641).
    ///
    /// 3.5.8 first: when the base URL is on this machine, a short pre-probe
    /// decides whether anything is listening at all, because a stopped local
    /// server leaves loopback connections hanging until the socket timeout.
    ///
    /// 3.6.6 then sends exactly one request — the JSON probe, which proves
    /// both the connection and structured output — instead of the old
    /// single-word test followed by a JSON test, each with its own ladder.
    fn test(&mut self) -> Result<(bool, String)> {
        if is_loopback_url(&self.base_url) && !loopback_is_listening(&self.base_url) {
            let detail = msg("server_connect_failed");
            return Ok((false, msg_fmt("test_fail", &[("detail", detail.as_str())])));
        }

        match self.generate(
            "Return ONLY this JSON object: {\"body_text\": \"OK\"}",
            Some("You answer with JSON only."),
            None,
            true,
            None,
        ) {
            Ok(raw) => {
                let structured = match parse_json_response(&raw) {
                    Some(value) => value.is_object(),
                    None => false,
                };
                if !structured {
                    return Ok((false, msg("test_json_fail")));
                }
                let mut message = msg_fmt("test_ok", &[("reply", "OK")]);
                if self.base_url.contains("localhost") || self.base_url.contains("127.0.0.1") {
                    message.push_str(&msg("test_local_hint"));
                }
                Ok((true, message))
            }
            Err(Error::Cancelled) => Err(Error::Cancelled),
            Err(other) => Ok((false, msg_fmt("test_fail", &[("detail", other.message())]))),
        }
    }
}

/// The message for a budget that ran out: how many seconds of silence the
/// caller was allowed.
fn stall_error(budget: Duration) -> Error {
    Error::msg(msg_fmt(
        "server_stall",
        &[("sec", &seconds_label(budget.as_secs_f64()))],
    ))
}

/// A whole number of seconds for the `{sec}` placeholder — Python's budgets
/// were integers.
fn seconds_label(seconds: f64) -> String {
    (seconds.round() as u64).to_string()
}

/// `True` for the values Python's truthiness treats as missing: `None`,
/// `null`, `false`, `0`, `""`, `[]` and `{}`.
fn is_falsy(value: Option<&Value>) -> bool {
    match value {
        None => true,
        Some(Value::Null) => true,
        Some(Value::Bool(false)) => true,
        Some(Value::Array(items)) => items.is_empty(),
        Some(Value::String(text)) => text.is_empty(),
        Some(Value::Object(fields)) => fields.is_empty(),
        // `0` and `0.0` are falsy in Python; every other number is truthy.
        Some(Value::Number(number)) => matches!(number.as_f64(), Some(value) if value == 0.0),
        _ => false,
    }
}

/// Add `extra`'s keys to `base` (both objects), as Python's `{**payload, …}`.
fn with_extra(base: &Value, extra: &Value) -> Value {
    let mut merged = base.clone();
    if let (Some(target), Some(additions)) = (merged.as_object_mut(), extra.as_object()) {
        for (key, value) in additions {
            target.insert(key.clone(), value.clone());
        }
    }
    merged
}

/// The reader thread: one request, its lines pushed into the channel.
///
/// `caps.first_content` is the socket read timeout, so a silent upstream is
/// cut off at the same point Python's `open(req, timeout=first_cap)` was.
fn read_stream(
    client: &reqwest::blocking::Client,
    url: &str,
    api_key: &str,
    payload: &Value,
    caps: StreamCaps,
    sender: Sender<StreamEvent>,
) {
    let response = client
        .post(url)
        .header("Content-Type", "application/json")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Accept", "text/event-stream")
        .json(payload)
        .timeout(caps.first_content)
        .send();
    let response = match response {
        Ok(response) => response,
        Err(err) => {
            let _ = sender.send(StreamEvent::Ended(transport_end(&err)));
            return;
        }
    };

    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        let body = response.text().unwrap_or_default();
        let _ = sender.send(StreamEvent::Status(
            status,
            body.chars().take(500).collect(),
        ));
        return;
    }

    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_lowercase();
    if !content_type.contains("text/event-stream") {
        let body = response.text().unwrap_or_default();
        let _ = sender.send(StreamEvent::Plain(body));
        return;
    }

    let mut reader = std::io::BufReader::new(response);
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                let _ = sender.send(StreamEvent::Ended(ReaderEnd::Eof));
                return;
            }
            Ok(_) => {
                // A failed send only means the main loop has given up.
                let _ = sender.send(StreamEvent::Line(line.clone()));
            }
            Err(err) => {
                let _ = sender.send(StreamEvent::Ended(read_end(&err)));
                return;
            }
        }
    }
}

/// Why a failed `send()` ends the stream.
fn transport_end(err: &reqwest::Error) -> ReaderEnd {
    if err.is_timeout() {
        ReaderEnd::TimedOut
    } else if is_connection_refused(err) {
        ReaderEnd::Refused
    } else {
        ReaderEnd::Other
    }
}

/// Why a failed read ends the stream.
fn read_end(err: &std::io::Error) -> ReaderEnd {
    if is_read_timeout(err) {
        ReaderEnd::TimedOut
    } else if err.kind() == std::io::ErrorKind::ConnectionRefused
        || matches!(err.raw_os_error(), Some(111) | Some(10061))
    {
        ReaderEnd::Refused
    } else {
        ReaderEnd::Other
    }
}

/// Whether an `io::Error` from the body read is a timeout.
///
/// `reqwest`'s `Read` impl reports one as `io::ErrorKind::Other` with the
/// `reqwest::Error` in the payload, so the chain has to be walked.
fn is_read_timeout(err: &std::io::Error) -> bool {
    use std::error::Error as _;
    if err.kind() == std::io::ErrorKind::TimedOut {
        return true;
    }
    if let Some(inner) = err.get_ref() {
        if let Some(http) = inner.downcast_ref::<reqwest::Error>() {
            if http.is_timeout() {
                return true;
            }
        }
    }
    let mut source = err.source();
    while let Some(current) = source {
        if let Some(http) = current.downcast_ref::<reqwest::Error>() {
            if http.is_timeout() {
                return true;
            }
        }
        source = current.source();
    }
    false
}

/// A transport failure before any HTTP response.
fn transport_outcome(err: reqwest::Error) -> PostOutcome {
    if err.is_timeout() {
        PostOutcome::TimedOut
    } else {
        PostOutcome::Transport(err)
    }
}

/// 3.5.8: is anything listening on the loopback address at all?
///
/// Neither `127.0.0.1` nor `::1` answering within [`PROBE_CONNECT`] means the
/// local server is down; without this the connection test hangs on a closed
/// port instead of reporting it.
fn loopback_is_listening(base_url: &str) -> bool {
    let https = base_url.trim().to_ascii_lowercase().starts_with("https://");
    let port = url::port(base_url).unwrap_or(if https { 443 } else { 80 });
    for host in ["127.0.0.1", "::1"] {
        // An IPv6 literal needs brackets to parse as a `SocketAddr`.
        let target = if host == "::1" {
            format!("[{host}]:{port}")
        } else {
            format!("{host}:{port}")
        };
        if let Ok(address) = target.parse::<std::net::SocketAddr>() {
            if std::net::TcpStream::connect_timeout(&address, PROBE_CONNECT).is_ok() {
                return true;
            }
        }
    }
    false
}

/// `_has_chat_capability(item)`: recognise explicit optional chat metadata,
/// never infer it from an ID.
///
/// `capabilities.chat` may be a literal `true`/`false`, `capabilities` may be
/// a list naming `"chat"`, or `supported_endpoints` may name the chat path.
/// Anything else — including a model whose ID merely *looks* chatty — is not
/// a claim about capability.
pub fn has_chat_capability(item: &Value) -> bool {
    let Some(fields) = item.as_object() else {
        return false;
    };
    match fields.get("capabilities") {
        Some(Value::Object(capabilities)) => match capabilities.get("chat") {
            Some(Value::Bool(false)) => return false,
            Some(Value::Bool(true)) => return true,
            _ => {}
        },
        Some(Value::Array(capabilities)) => {
            if capabilities
                .iter()
                .any(|entry| entry.as_str() == Some("chat"))
            {
                return true;
            }
        }
        _ => {}
    }
    match fields.get("supported_endpoints").and_then(Value::as_array) {
        Some(endpoints) => endpoints.iter().any(|endpoint| {
            matches!(
                endpoint.as_str(),
                Some("/v1/chat/completions") | Some("/chat/completions")
            )
        }),
        None => false,
    }
}

/// Append the text carried by a `delta.content` / `message.content` value to
/// `parts`.
///
/// A plain string is appended when non-empty; a list of parts contributes the
/// `text` of every part whose `type` is absent, `null` or `"text"`. Both the
/// streaming path and [`extract_content`] accept either shape, because some
/// servers answer with a list.
fn collect_delta(content: Option<&Value>, parts: &mut Vec<String>) {
    let Some(content) = content else { return };
    if let Some(text) = content.as_str() {
        if !text.is_empty() {
            parts.push(text.to_string());
        }
        return;
    }
    let Some(list) = content.as_array() else {
        return;
    };
    for part in list {
        let Some(fields) = part.as_object() else {
            continue;
        };
        match fields.get("type") {
            None | Some(Value::Null) => {}
            Some(Value::String(kind)) if kind.as_str() == "text" => {}
            _ => continue,
        }
        if let Some(text) = fields.get("text").and_then(Value::as_str) {
            if !text.is_empty() {
                parts.push(text.to_string());
            }
        }
    }
}

/// `_extract_content(resp)`: `choices[0].message.content`, trimmed, or `None`.
pub fn extract_content(resp: &Value) -> Option<String> {
    let content = resp
        .get("choices")
        .and_then(Value::as_array)?
        .first()?
        .get("message")?
        .get("content")?;
    if let Some(text) = content.as_str() {
        let trimmed = text.trim();
        return if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }
    let mut texts = Vec::new();
    collect_delta(Some(content), &mut texts);
    let trimmed = texts.join("\n").trim().to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// `_finish_of(resp)`: `choices[0].finish_reason`, or `None`.
pub fn finish_of(resp: &Value) -> Option<String> {
    resp.get("choices")
        .and_then(Value::as_array)?
        .first()?
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// `_checked_text(text, finish)`: a truncated reply is reported as such here,
/// because downstream it would otherwise surface as a vague "invalid JSON".
///
/// `text` is `None` when the server answered with no message content at all,
/// which Python's `if not text` treats exactly like an empty string.
pub fn checked_text(text: Option<&str>, finish: Option<&str>) -> Result<String> {
    if matches!(finish, Some("length") | Some("max_tokens")) {
        return Err(Error::msg(msg("truncated_error")));
    }
    match text {
        Some(text) if !text.is_empty() => Ok(text.to_string()),
        _ => Err(Error::msg(msg("empty_response"))),
    }
}

#[cfg(test)]
mod tests {
    use super::super::is_loopback_url;
    use super::*;
    use base64::Engine as _;
    use std::io::{Read as _, Write as _};
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    // ------------------------------------------------------------------
    // a one-shot fixture server
    // ------------------------------------------------------------------

    /// One canned reply. `serve` hands out one per connection, in order,
    /// repeating the last one once the script runs out — the same shape as
    /// `tests/test_streaming_3419.py`'s `FakeOpener`.
    #[derive(Clone)]
    struct Scripted {
        status: u16,
        content_type: &'static str,
        body: String,
        /// Write this many bytes, sleep `pause`, then write the rest: a server
        /// that goes quiet mid-stream.
        pause_after: Option<usize>,
        pause: Duration,
    }

    impl Scripted {
        fn json(body: &str) -> Self {
            Scripted {
                status: 200,
                content_type: "application/json",
                body: body.to_string(),
                pause_after: None,
                pause: Duration::ZERO,
            }
        }

        fn sse(body: &str) -> Self {
            Scripted {
                content_type: "text/event-stream",
                ..Scripted::json(body)
            }
        }

        fn status(code: u16, body: &str) -> Self {
            Scripted {
                status: code,
                ..Scripted::json(body)
            }
        }

        fn quiet(mut self, pause_after: usize, pause: Duration) -> Self {
            self.pause_after = Some(pause_after);
            self.pause = pause;
            self
        }
    }

    /// What the fixture server saw, in order.
    #[derive(Debug, Clone)]
    struct Recorded {
        method: String,
        path: String,
        body: Value,
    }

    struct Fixture {
        base_url: String,
        requests: Arc<Mutex<Vec<Recorded>>>,
        stop: Arc<AtomicBool>,
    }

    impl Fixture {
        fn requests(&self) -> Vec<Recorded> {
            self.requests.lock().unwrap().clone()
        }

        /// The request bodies only — what the payload assertions need.
        fn bodies(&self) -> Vec<Value> {
            self.requests()
                .into_iter()
                .map(|recorded| recorded.body)
                .collect()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Bind an ephemeral loopback port and answer one connection per scripted
    /// reply until the fixture is dropped.
    fn serve(script: &[Scripted]) -> Fixture {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        // Non-blocking `accept` so the stop flag is noticed between
        // connections instead of blocking forever on the next one.
        listener.set_nonblocking(true).expect("nonblocking");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let sink = Arc::clone(&requests);
        let flag = Arc::clone(&stop);
        let script = script.to_vec();
        std::thread::spawn(move || {
            let mut index = 0usize;
            loop {
                if flag.load(Ordering::Relaxed) {
                    break;
                }
                match listener.accept() {
                    Ok((mut stream, _peer)) => {
                        // The accepted socket inherits the listener's mode;
                        // the request/response exchange is blocking.
                        stream.set_nonblocking(false).expect("blocking");
                        let entry = script
                            .get(index)
                            .or_else(|| script.last())
                            .cloned()
                            .expect("at least one scripted reply");
                        index += 1;
                        if !serve_one(&mut stream, &entry, &sink) {
                            // A bare TCP probe consumed this connection: it is
                            // not a request, so it must not consume a script slot.
                            index = index.saturating_sub(1);
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        Fixture {
            base_url: format!("http://{addr}/v1"),
            requests,
            stop,
        }
    }

    /// Answer one connection. Returns whether a request was recorded, so the
    /// caller can tell a real request from a bare loopback probe (3.5.8's
    /// `loopback_is_listening` opens one and sends nothing).
    fn serve_one(
        stream: &mut TcpStream,
        entry: &Scripted,
        sink: &Arc<Mutex<Vec<Recorded>>>,
    ) -> bool {
        let mut reader = std::io::BufReader::new(stream.try_clone().expect("clone"));
        let mut request_line = String::new();
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let trimmed = line.trim_end();
            if trimmed.is_empty() {
                break;
            }
            if request_line.is_empty() {
                request_line = trimmed.to_string();
            }
            if let Some((key, value)) = trimmed.split_once(':') {
                if key.eq_ignore_ascii_case("content-length") {
                    content_length = value.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            let _ = reader.read_exact(&mut body);
        }
        let mut words = request_line.split_whitespace();
        if request_line.is_empty() {
            // Nothing was sent: answer anyway and let the probe close.
            let _ = stream.flush();
            let _ = stream.shutdown(Shutdown::Write);
            return false;
        }
        sink.lock().unwrap().push(Recorded {
            method: words.next().unwrap_or_default().to_string(),
            path: words.next().unwrap_or_default().to_string(),
            body: serde_json::from_str::<Value>(&String::from_utf8_lossy(&body))
                .unwrap_or(Value::Null),
        });

        // A *quiet* reply deliberately carries no `Content-Length`: with one,
        // `reqwest`'s body ends as soon as the declared bytes arrive and the
        // reader sees EOF instead of silence. Without it the body is
        // delimited by the close, so a mid-stream pause really is a pause.
        let head = match entry.pause_after {
            Some(_) => format!(
                "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nConnection: close\r\n\r\n",
                entry.status,
                reason(entry.status),
                entry.content_type
            ),
            None => format!(
                "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                entry.status,
                reason(entry.status),
                entry.content_type,
                entry.body.len()
            ),
        };
        let _ = stream.set_nodelay(true);
        let _ = stream.write_all(head.as_bytes());
        let bytes = entry.body.as_bytes();
        match entry.pause_after {
            // `at` may equal the length: writing everything and then going
            // quiet is exactly what a stalled upstream does.
            Some(at) if at <= bytes.len() => {
                let _ = stream.write_all(&bytes[..at]);
                let _ = stream.flush();
                std::thread::sleep(entry.pause);
                let _ = stream.write_all(&bytes[at..]);
            }
            _ => {
                let _ = stream.write_all(bytes);
            }
        }
        let _ = stream.flush();
        let _ = stream.shutdown(Shutdown::Write);
        true
    }

    fn reason(code: u16) -> &'static str {
        match code {
            200 => "OK",
            400 => "Bad Request",
            401 => "Unauthorized",
            422 => "Unprocessable Entity",
            429 => "Too Many Requests",
            500 => "Internal Server Error",
            502 => "Bad Gateway",
            503 => "Service Unavailable",
            _ => "Status",
        }
    }

    fn engine_at(base_url: &str, model: &str) -> OpenAiCompatEngine {
        OpenAiCompatEngine::new(base_url, "", model, 0.1, "").expect("engine")
    }

    // ------------------------------------------------------------------
    // SSE fixtures
    // ------------------------------------------------------------------

    fn sse_delta(text: &str) -> String {
        format!(
            "data: {}\n",
            json!({ "choices": [{ "delta": { "content": text }, "finish_reason": Value::Null }] })
        )
    }

    fn sse_finish(reason: &str) -> String {
        format!(
            "data: {}\n",
            json!({ "choices": [{ "delta": {}, "finish_reason": reason }] })
        )
    }

    /// A complete, well-formed SSE reply: one delta, then the finish reason,
    /// then `[DONE]`.
    fn sse_reply(text: &str) -> String {
        format!("{}{}data: [DONE]\n", sse_delta(text), sse_finish("stop"))
    }

    /// A catalog reply, as `{"data": entries}`.
    fn catalog(entries: Value) -> Scripted {
        Scripted::json(&json!({ "data": entries }).to_string())
    }

    /// A plain (non-streaming) chat reply carrying `content`.
    fn chat_reply(content: &str) -> Scripted {
        Scripted::json(
            &json!({ "choices": [{ "message": { "content": content },
                                  "finish_reason": "stop" }] })
            .to_string(),
        )
    }

    // ------------------------------------------------------------------
    // construction
    // ------------------------------------------------------------------

    /// `OpenAICompatEngine("", "", "", 0.1, "")` — the defaults every local
    /// server relies on.
    #[test]
    fn defaults_match_python() {
        let engine = OpenAiCompatEngine::new("", "", "", 0.1, "").expect("engine");
        assert_eq!(engine.base_url(), crate::config::OPENAI_LOOPBACK_BASE_URL);
        assert_eq!(engine.api_key(), "not-needed");
        assert_eq!(engine.model(), "");
        assert_eq!(engine.temperature(), 0.1);
        assert_eq!(engine.proxy_url(), "");
        assert_eq!(engine.provider(), Provider::OpenAi);
        assert_eq!(engine.provider_name(), "openai");
        assert_eq!(
            engine.chat_url(),
            format!(
                "{}/chat/completions",
                crate::config::OPENAI_LOOPBACK_BASE_URL
            )
        );
    }

    /// Trailing slashes go, an explicit key and model are kept, and a proxy is
    /// recorded trimmed.
    #[test]
    fn explicit_values_are_trimmed_and_kept() {
        let engine = OpenAiCompatEngine::new(
            "  http://gw.example.com/v1///  ",
            "  sk-fixture  ",
            "  some-model  ",
            0.7,
            "  http://p:3128  ",
        )
        .expect("engine");
        assert_eq!(engine.base_url(), "http://gw.example.com/v1");
        assert_eq!(engine.api_key(), "sk-fixture");
        assert_eq!(engine.model(), "some-model");
        assert_eq!(engine.temperature(), 0.7);
        assert_eq!(engine.proxy_url(), "http://p:3128");
        assert_eq!(
            engine.chat_url(),
            "http://gw.example.com/v1/chat/completions"
        );
        // A whitespace-only model is blank, so discovery still runs.
        let engine = OpenAiCompatEngine::new("http://x/v1", "k", "   ", 0.1, "").expect("e");
        assert_eq!(engine.model(), "");
    }

    /// The loopback guard: a local server is reached directly, and an explicit
    /// proxy overrides that.
    #[test]
    fn a_loopback_base_url_goes_direct() {
        assert!(is_loopback_url(
            engine_at("http://127.0.0.1:8080/v1", "m").base_url()
        ));
        let proxied =
            OpenAiCompatEngine::new("http://127.0.0.1:8080/v1", "k", "m", 0.1, "http://p:3128")
                .expect("engine");
        assert_eq!(proxied.proxy_url(), "http://p:3128");
        assert!(is_loopback_url(proxied.base_url()));
    }

    /// The stream budgets are a field, and the shipped set is Python's.
    #[test]
    fn stream_caps_default_to_the_python_constants() {
        let caps = StreamCaps::default();
        assert_eq!(caps.first_content, Duration::from_secs(480));
        assert_eq!(caps.stall, Duration::from_secs(90));
        assert_eq!(caps.total, Duration::from_secs(1500));
        assert_eq!(STREAM_FIRST_CONTENT_SEC, 480);
        assert_eq!(STREAM_STALL_SEC, 90);
        assert_eq!(STREAM_TOTAL_CAP_SEC, 1500);
        assert_eq!(REQUEST_TIMEOUT_SEC, 600);
        assert_eq!(TEST_TIMEOUT_SEC, 30);
        assert_eq!(MODEL_LIST_TIMEOUT_SEC, 20);
        assert_eq!(TEST_STREAM_FIRST_CONTENT_SEC, 30);
        assert_eq!(TEST_STREAM_TOTAL_CAP_SEC, 45);

        let mut engine = engine_at("http://127.0.0.1:1/v1", "m");
        engine.set_stream_caps(StreamCaps {
            first_content: Duration::from_millis(1),
            stall: Duration::from_millis(2),
            total: Duration::from_millis(3),
        });
        assert_eq!(engine.stream_caps().first_content, Duration::from_millis(1));
        // In test mode the tighter budgets win.
        engine.base_mut().set_test_mode(true);
        assert_eq!(engine.stream_caps().stall, Duration::from_secs(30));
    }

    /// `Engine::generate`'s payload: the system message, the temperature, and
    /// the image part.
    #[test]
    fn the_request_payload_carries_system_and_image() {
        let engine = engine_at("http://127.0.0.1:1/v1", "m");
        let text_only = engine.request_payload("p", Some("SYS"), None);
        assert_eq!(text_only["model"], json!("m"));
        assert_eq!(text_only["temperature"], json!(0.1));
        let messages = text_only["messages"].as_array().expect("messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], json!("system"));
        assert_eq!(messages[0]["content"], json!("SYS"));
        assert_eq!(messages[1]["role"], json!("user"));
        assert_eq!(messages[1]["content"], json!("p"));

        // No system at all: one message, and an empty one is dropped too.
        assert_eq!(
            engine.request_payload("p", None, None)["messages"]
                .as_array()
                .expect("m")
                .len(),
            1
        );
        assert_eq!(
            engine.request_payload("p", Some(""), None)["messages"]
                .as_array()
                .expect("m")
                .len(),
            1
        );

        let with_image = engine.request_payload("p", None, Some(b"\x89PNG"));
        let content = with_image["messages"][0]["content"]
            .as_array()
            .expect("content");
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["text"], json!("p"));
        assert_eq!(content[1]["type"], json!("image_url"));
        let url = content[1]["image_url"]["url"].as_str().expect("url");
        let expected = base64::engine::general_purpose::STANDARD.encode([0x89u8, b'P', b'N', b'G']);
        assert_eq!(url, &format!("data:image/png;base64,{expected}"));

        // An empty slice is Python's falsy `image_png`: text content only.
        assert!(engine.request_payload("p", None, Some(b""))["messages"][0]["content"].is_string());
    }

    /// The streaming ladder: the JSON-forcing variant first, plain streaming
    /// second, and one plain variant when `json_mode` is off.
    #[test]
    fn stream_variants_are_most_demanding_first() {
        let engine = engine_at("http://127.0.0.1:1/v1", "m");
        let payload = engine.request_payload("p", None, None);

        let variants = engine.stream_variants(&payload, true);
        assert_eq!(variants.len(), 2);
        assert_eq!(variants[0]["stream"], json!(true));
        assert_eq!(
            variants[0]["response_format"],
            json!({ "type": "json_object" })
        );
        assert!(variants[1].get("response_format").is_none());
        assert_eq!(variants[1]["stream"], json!(true));
        // Both keep the chat payload.
        assert_eq!(variants[0]["model"], json!("m"));

        assert_eq!(engine.stream_variants(&payload, false).len(), 1);
    }

    // ------------------------------------------------------------------
    // model discovery (`tests/test_model_discovery.py`)
    // ------------------------------------------------------------------

    /// The first *explicitly* chat-capable model wins, in the server's order.
    #[test]
    fn discovery_picks_the_first_chat_capable_model() {
        let fixture = serve(&[
            catalog(json!([
                { "id": "embedding-first", "capabilities": ["embeddings"] },
                { "id": "speech-second", "supported_endpoints": ["/v1/audio/speech"] },
                { "id": "image-third", "capabilities": { "chat": false } },
                { "id": "unknown-fourth" },
                { "id": "translator", "capabilities": { "chat": true } },
            ])),
            chat_reply("OK"),
        ]);
        let mut engine = engine_at(&fixture.base_url, "");
        assert_eq!(
            engine
                .generate("fixture", None, None, true, None)
                .expect("reply"),
            "OK"
        );
        assert_eq!(engine.model(), "translator");

        let requests = fixture.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].method, "GET");
        assert_eq!(requests[0].path, "/v1/models");
        assert_eq!(requests[1].method, "POST");
        assert_eq!(requests[1].path, "/v1/chat/completions");
        assert_eq!(requests[1].body["model"], json!("translator"));
        assert_eq!(
            requests[1].body["response_format"],
            json!({ "type": "json_object" })
        );
    }

    /// `_has_chat_capability`: explicit metadata only — never an ID that
    /// merely looks chatty.
    #[test]
    fn chat_capability_metadata_is_recognised() {
        assert!(has_chat_capability(
            &json!({ "id": "x", "capabilities": ["tools", "chat"] })
        ));
        assert!(has_chat_capability(
            &json!({ "id": "x", "capabilities": { "chat": true } })
        ));
        for endpoint in ["/v1/chat/completions", "/chat/completions"] {
            assert!(
                has_chat_capability(&json!({
                    "id": "x",
                    "supported_endpoints": [endpoint]
                })),
                "{endpoint}"
            );
        }

        // An explicit `false` beats an endpoint hint.
        assert!(!has_chat_capability(&json!({
            "id": "x",
            "capabilities": { "chat": false },
            "supported_endpoints": ["/v1/chat/completions"]
        })));
        assert!(!has_chat_capability(
            &json!({ "id": "x", "supported_endpoints": ["/v1/embeddings"] })
        ));
        assert!(!has_chat_capability(
            &json!({ "id": "x", "supported_endpoints": [null, {}, 42] })
        ));
        assert!(!has_chat_capability(&json!({ "id": "x" })));
        // A bare string entry carries no metadata at all.
        assert!(!has_chat_capability(&json!("chat-looking-name")));
    }

    /// Truthy or malformed `capabilities` prove nothing.
    #[test]
    fn malformed_capabilities_do_not_prove_chat_support() {
        for capabilities in [
            json!({ "chat": "true" }),
            json!({ "chat": 1 }),
            json!("chat"),
            Value::Null,
            json!(42),
            json!({ "chat": [] }),
        ] {
            let fixture = serve(&[catalog(
                json!([{ "id": "model", "capabilities": capabilities.clone() }]),
            )]);
            let mut engine = engine_at(&fixture.base_url, "");
            let err = engine
                .generate("fixture", None, None, false, None)
                .unwrap_err();
            assert_eq!(
                err.message(),
                msg("model_chat_not_identified"),
                "{capabilities}"
            );
        }
    }

    /// A catalog with no capability metadata at all keeps the historical
    /// behaviour: the first advertised model.
    #[test]
    fn a_catalog_without_metadata_keeps_the_first_entry() {
        let fixture = serve(&[catalog(json!([{ "id": "looks-like-a-chat-model" }]))]);
        let mut engine = engine_at(&fixture.base_url, "");
        engine.discover_model().expect("model");
        assert_eq!(engine.model(), "looks-like-a-chat-model");

        // The legacy `models` container of plain strings behaves the same.
        let fixture = serve(&[Scripted::json(
            &json!({ "models": ["chat-looking-name", "embedding-looking-name"] }).to_string(),
        )]);
        let mut engine = engine_at(&fixture.base_url, "");
        engine.discover_model().expect("model");
        assert_eq!(engine.model(), "chat-looking-name");
    }

    /// Once a server speaks capability metadata anywhere, an entry without
    /// proof of chat support is never selected automatically.
    #[test]
    fn metadata_anywhere_disables_the_legacy_fallback() {
        let fixture = serve(&[catalog(json!([
            { "id": "plain-first" },
            { "id": "embedding-second", "capabilities": ["embeddings"] },
        ]))]);
        let mut engine = engine_at(&fixture.base_url, "");
        let err = engine
            .generate("fixture", None, None, false, None)
            .unwrap_err();
        assert_eq!(err.message(), msg("model_chat_not_identified"));
        // Nothing was chosen, so the next call asks again.
        assert_eq!(engine.model(), "");
        assert_eq!(
            fixture.requests().len(),
            1,
            "no POST after a failed discovery"
        );
    }

    /// The legacy `models` container and the `name` field.
    #[test]
    fn a_legacy_catalog_and_the_name_field_are_supported() {
        let fixture = serve(&[Scripted::json(
            &json!({ "models": [{ "name": " local-chat ", "capabilities": { "chat": true } }] })
                .to_string(),
        )]);
        let mut engine = engine_at(&fixture.base_url, "");
        engine.discover_model().expect("model");
        assert_eq!(engine.model(), "local-chat");
    }

    /// Malformed rows and blank IDs are skipped.
    #[test]
    fn malformed_rows_and_blank_ids_are_skipped() {
        let fixture = serve(&[catalog(json!([
            null,
            9,
            {},
            { "id": " ", "capabilities": ["chat"] },
            { "id": 42, "capabilities": ["chat"] },
            { "id": "valid", "capabilities": ["chat"] },
        ]))]);
        let mut engine = engine_at(&fixture.base_url, "");
        engine.discover_model().expect("model");
        assert_eq!(engine.model(), "valid");
    }

    /// An empty or malformed catalog names the URL it asked.
    #[test]
    fn an_empty_catalog_names_the_url() {
        for payload in [
            json!({}),
            json!({ "data": [] }),
            Value::Null,
            json!([]),
            json!({ "data": 17 }),
            json!({ "data": { "id": "not-a-list" } }),
        ] {
            let fixture = serve(&[Scripted::json(&payload.to_string())]);
            let mut engine = engine_at(&fixture.base_url, "");
            let err = engine
                .generate("fixture", None, None, false, None)
                .unwrap_err();
            assert_eq!(
                err.message(),
                format!(
                    "{}\n{}",
                    msg("model_not_set"),
                    msg_fmt(
                        "model_none_returned",
                        &[("url", &format!("{}/models", fixture.base_url))]
                    )
                ),
                "{payload}"
            );
        }
    }

    /// A catalog that is not JSON at all is the three-line error.
    #[test]
    fn an_unparsable_catalog_is_a_three_line_error() {
        let fixture = serve(&[Scripted::status(401, "unauthorized")]);
        let mut engine = engine_at(&fixture.base_url, "");
        let err = engine
            .generate("fixture", None, None, false, None)
            .unwrap_err();
        assert_eq!(
            err.message(),
            format!(
                "{}\n{}\n{}",
                msg("model_not_set"),
                msg("model_empty"),
                msg("model_list_failed")
            )
        );
        assert_eq!(fixture.requests().len(), 1);
    }

    /// An explicit model bypasses discovery entirely and is sent unchanged.
    #[test]
    fn an_explicit_model_bypasses_discovery() {
        let fixture = serve(&[chat_reply("OK")]);
        let mut engine = engine_at(&fixture.base_url, "operator-selected-model");
        assert_eq!(
            engine
                .generate("fixture", None, None, false, None)
                .expect("reply"),
            "OK"
        );
        let requests = fixture.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].method, "POST");
        assert_eq!(requests[0].body["model"], json!("operator-selected-model"));
    }

    /// A discovered model is reused: no second catalog request.
    #[test]
    fn a_discovered_model_is_not_re_discovered() {
        let reply = chat_reply("OK");
        let fixture = serve(&[
            catalog(json!([{ "id": "chat", "capabilities": ["chat"] }])),
            reply.clone(),
            reply,
        ]);
        let mut engine = engine_at(&fixture.base_url, "");
        engine
            .generate("first", None, None, false, None)
            .expect("first");
        engine
            .generate("second", None, None, false, None)
            .expect("second");
        let methods: Vec<String> = fixture
            .requests()
            .into_iter()
            .map(|recorded| recorded.method)
            .collect();
        assert_eq!(methods, vec!["GET", "POST", "POST"]);
    }

    // ------------------------------------------------------------------
    // streaming (`tests/test_streaming_3419.py`)
    // ------------------------------------------------------------------

    /// Deltas are assembled in order, and `on_delta` receives accumulated
    /// snapshots throttled to `DELTA_EMIT` — so a two-delta reply emits once.
    #[test]
    fn streaming_assembles_the_reply_and_emits_snapshots() {
        let fixture = serve(&[Scripted::sse(&format!(
            "{}{}{}data: [DONE]\n",
            sse_delta("{\"body_text\": \"سلام "),
            sse_delta("دنیا\"}"),
            sse_finish("stop")
        ))]);
        let mut engine = engine_at(&fixture.base_url, "m");
        let mut snapshots: Vec<String> = Vec::new();
        let mut sink = |text: &str| snapshots.push(text.to_string());
        let out = engine
            .generate("p", None, None, true, Some(&mut sink))
            .expect("reply");

        assert_eq!(out, "{\"body_text\": \"سلام دنیا\"}");
        assert_eq!(snapshots.len(), 1, "{snapshots:?}");
        // The snapshot is the accumulated reply *as of that delta*, not the
        // finished one: the 0.8s throttle is what keeps the second delta
        // silent, and `on_delta` is only ever fed prefixes.
        assert_eq!(snapshots[0], "{\"body_text\": \"سلام ");
        assert!(out.starts_with(&snapshots[0]), "{out}");

        let body = &fixture.bodies()[0];
        assert_eq!(body["stream"], json!(true));
        assert_eq!(body["response_format"], json!({ "type": "json_object" }));
        assert_eq!(body["model"], json!("m"));
    }

    /// A server that rejects `stream` costs every streaming variant, and one
    /// plain request answers instead.
    #[test]
    fn a_rejected_stream_falls_back_to_a_plain_post() {
        let rejected = Scripted::status(400, "{\"error\": \"stream is not supported\"}");
        let fixture = serve(&[rejected.clone(), rejected, chat_reply("ok")]);
        let mut engine = engine_at(&fixture.base_url, "m");
        assert_eq!(
            engine.generate("p", None, None, true, None).expect("reply"),
            "ok"
        );

        let requests = fixture.requests();
        assert_eq!(requests.len(), 3);
        assert!(requests[..2]
            .iter()
            .all(|recorded| recorded.body.get("stream") == Some(&json!(true))));
        assert!(requests[2].body.get("stream").is_none());
        assert_eq!(
            requests[2].body["response_format"],
            json!({ "type": "json_object" })
        );
    }

    /// A server that rejects `response_format` keeps streaming without it.
    #[test]
    fn a_rejected_response_format_continues_without_it() {
        let fixture = serve(&[
            Scripted::status(400, "response_format not supported"),
            Scripted::sse(&sse_reply("hello")),
        ]);
        let mut engine = engine_at(&fixture.base_url, "m");
        assert_eq!(
            engine.generate("p", None, None, true, None).expect("reply"),
            "hello"
        );

        let requests = fixture.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].body["stream"], json!(true));
        assert!(requests[1].body.get("response_format").is_none());
    }

    /// A server that ignores `stream` and answers with one JSON document is
    /// read the way the plain path would.
    #[test]
    fn a_plain_json_answer_to_a_stream_request() {
        let fixture = serve(&[chat_reply("plain-ok")]);
        let mut engine = engine_at(&fixture.base_url, "m");
        assert_eq!(
            engine
                .generate("p", None, None, false, None)
                .expect("reply"),
            "plain-ok"
        );
        assert_eq!(fixture.requests().len(), 1);
    }

    /// An upstream failure reported *inside* the stream is transient: it is
    /// retried like a dropped connection.
    #[test]
    fn an_upstream_error_mid_stream_retries() {
        let error_line = format!(
            "data: {}\n",
            json!({ "error": { "message": "upstream connection lost" } })
        );
        let fixture = serve(&[
            Scripted::sse(&error_line),
            Scripted::sse(&sse_reply("recovered")),
        ]);
        let mut engine = engine_at(&fixture.base_url, "m");
        assert_eq!(
            engine
                .generate("p", None, None, false, None)
                .expect("reply"),
            "recovered"
        );
        assert_eq!(fixture.requests().len(), 2);
    }

    /// A line that is not JSON is skipped, exactly like Python's
    /// `except ValueError: continue` — the stream still ends cleanly.
    #[test]
    fn an_unparsable_sse_line_is_skipped() {
        let fixture = serve(&[Scripted::sse("data: not json at all\n")]);
        let mut engine = engine_at(&fixture.base_url, "m");
        let err = engine.generate("p", None, None, false, None).unwrap_err();
        assert_eq!(err.message(), msg("empty_response"));
        assert_eq!(
            fixture.requests().len(),
            1,
            "a skipped line is not a failure"
        );
    }

    /// A non-SSE body that is not JSON is a broken stream, and a broken stream
    /// is retried like the old `_post` retried a corrupt body.
    #[test]
    fn a_corrupt_plain_body_retries() {
        let fixture = serve(&[Scripted::json("not json at all"), chat_reply("recovered")]);
        let mut engine = engine_at(&fixture.base_url, "m");
        assert_eq!(
            engine
                .generate("p", None, None, false, None)
                .expect("reply"),
            "recovered"
        );
        assert_eq!(fixture.requests().len(), 2);
    }

    /// Silence past the stall budget ends the stream with a clear error, and a
    /// stall is never retried.
    #[test]
    fn a_stalled_stream_fails_fast_without_retrying() {
        let head = sse_delta("سلام ");
        let body = format!("{head}{}data: [DONE]\n", sse_finish("stop"));
        let fixture = serve(&[Scripted::sse(&body).quiet(head.len(), Duration::from_secs(5))]);
        let mut engine = engine_at(&fixture.base_url, "m");
        engine.set_stream_caps(StreamCaps {
            first_content: Duration::from_secs(2),
            stall: Duration::from_secs(1),
            total: Duration::from_secs(10),
        });

        let started = Instant::now();
        let err = engine.generate("p", None, None, false, None).unwrap_err();
        assert_eq!(err.message(), msg_fmt("server_stall", &[("sec", "1")]));
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(fixture.requests().len(), 1, "a stall must not retry");
    }

    /// The first-content budget is the one in force before any token arrives.
    #[test]
    fn a_silent_stream_reports_the_first_content_budget() {
        let fixture = serve(&[Scripted::sse("").quiet(0, Duration::from_secs(5))]);
        let mut engine = engine_at(&fixture.base_url, "m");
        engine.set_stream_caps(StreamCaps {
            first_content: Duration::from_secs(1),
            stall: Duration::from_secs(30),
            total: Duration::from_secs(30),
        });
        let err = engine.generate("p", None, None, false, None).unwrap_err();
        assert_eq!(err.message(), msg_fmt("server_stall", &[("sec", "1")]));
    }

    /// The total cap ends a runaway stream even while tokens keep arriving.
    #[test]
    fn the_total_cap_ends_a_runaway_stream() {
        let head = format!("{}{}", sse_delta("a"), sse_delta("b"));
        let fixture = serve(&[Scripted::sse(&head).quiet(head.len(), Duration::from_secs(5))]);
        let mut engine = engine_at(&fixture.base_url, "m");
        engine.set_stream_caps(StreamCaps {
            first_content: Duration::from_secs(30),
            stall: Duration::from_secs(30),
            total: Duration::from_millis(600),
        });
        let started = Instant::now();
        let err = engine.generate("p", None, None, false, None).unwrap_err();
        assert_eq!(err.message(), msg("server_timeout"));
        assert!(started.elapsed() < Duration::from_secs(4));
        assert_eq!(fixture.requests().len(), 1);
    }

    /// A refused connection is final: retrying only made the connection test
    /// take 46s.
    #[test]
    fn a_refused_connection_is_final() {
        // Port 1 sits outside the ephemeral range, so no parallel test's
        // fixture server can have taken it.
        let mut engine = engine_at("http://127.0.0.1:1/v1", "m");
        let err = engine.generate("p", None, None, false, None).unwrap_err();
        assert_eq!(err.message(), msg("server_connect_failed"));
    }

    /// 429 is quota, and quota is final.
    #[test]
    fn a_quota_status_is_final() {
        let fixture = serve(&[Scripted::status(429, "rate limited")]);
        let mut engine = engine_at(&fixture.base_url, "m");
        let err = engine.generate("p", None, None, false, None).unwrap_err();
        assert!(err.is_quota(), "{}", err.message());
        assert_eq!(err.message(), msg("server_quota"));
        assert_eq!(fixture.requests().len(), 1);
    }

    /// A busy code with no attempt left is reported through
    /// `server_http_message`, never with the raw body.
    #[test]
    fn a_busy_status_is_never_the_raw_body() {
        let fixture = serve(&[Scripted::status(
            503,
            "UNAVAILABLE high demand raw-secret-detail",
        )]);
        let mut engine = engine_at(&fixture.base_url, "m");
        engine.base_mut().set_test_mode(true); // one attempt, no ladder
        let err = engine.generate("p", None, None, false, None).unwrap_err();
        assert_eq!(err.message(), msg("model_busy"));
        assert!(
            !err.message().contains("raw-secret-detail"),
            "{}",
            err.message()
        );
    }

    // ------------------------------------------------------------------
    // the pure helpers
    // ------------------------------------------------------------------

    /// `_checked_text`: a truncated reply is reported as such, and a missing
    /// or empty one is the same failure.
    #[test]
    fn checked_text_reports_truncation_and_emptiness() {
        assert_eq!(checked_text(Some("ok"), Some("stop")).expect("ok"), "ok");
        assert_eq!(
            checked_text(Some("ok"), None).expect("ok"),
            "ok",
            "a missing finish reason is not truncation"
        );
        for reason in ["length", "max_tokens"] {
            assert_eq!(
                checked_text(Some("partial"), Some(reason))
                    .unwrap_err()
                    .message(),
                msg("truncated_error"),
                "{reason}"
            );
        }
        // Python's `if not text`: `None` and `""` are the same failure.
        assert_eq!(
            checked_text(None, Some("stop")).unwrap_err().message(),
            msg("empty_response")
        );
        assert_eq!(
            checked_text(Some(""), None).unwrap_err().message(),
            msg("empty_response")
        );
    }

    /// `_extract_content` / `_finish_of`: string content, list content, and
    /// every way a reply can carry neither.
    #[test]
    fn extract_content_reads_the_message_content() {
        let resp = json!({
            "choices": [{ "message": { "content": "  سلام  " }, "finish_reason": "stop" }]
        });
        assert_eq!(extract_content(&resp).as_deref(), Some("سلام"));
        assert_eq!(finish_of(&resp), Some("stop".to_string()));

        // Some servers answer with a list of parts; the non-text ones go.
        let list = json!({
            "choices": [{ "message": { "content": [
                { "type": "text", "text": "first" },
                { "type": "image", "text": "ignored" },
                { "text": "second" },
            ] } }]
        });
        assert_eq!(extract_content(&list).as_deref(), Some("first\nsecond"));
        assert_eq!(finish_of(&list), None);

        // Whitespace-only content is nothing at all.
        assert_eq!(
            extract_content(&json!({ "choices": [{ "message": { "content": "  " } }] })),
            None
        );

        for empty in [
            json!({}),
            json!({ "choices": [] }),
            json!({ "choices": [{ "message": {} }] }),
            json!({ "choices": [{ "message": { "content": null } }] }),
            json!("not an object"),
        ] {
            assert_eq!(extract_content(&empty), None, "{empty}");
            assert_eq!(finish_of(&empty), None, "{empty}");
        }
        // A finish reason that is present but not a string is not one either.
        assert_eq!(
            finish_of(&json!({ "choices": [{ "finish_reason": 7 }] })),
            None
        );
    }

    /// Python's truthiness, as `is_falsy` reproduces it.
    #[test]
    fn python_truthiness_is_reproduced() {
        for value in [
            Value::Null,
            json!(false),
            json!([]),
            json!(""),
            json!({}),
            json!(0),
            json!(0.0),
        ] {
            assert!(is_falsy(Some(&value)), "{value}");
        }
        let missing: Option<&Value> = None;
        assert!(is_falsy(missing));
        for value in [
            json!(true),
            json!([0]),
            json!("x"),
            json!({"a": 1}),
            json!(1),
            json!(-1),
            json!(0.5),
        ] {
            assert!(!is_falsy(Some(&value)), "{value}");
        }
    }

    /// `{**payload, …}`.
    #[test]
    fn with_extra_merges_the_keys() {
        let base = json!({ "model": "m", "messages": [] });
        let merged = with_extra(&base, &json!({ "stream": true }));
        assert_eq!(merged["model"], json!("m"));
        assert_eq!(merged["stream"], json!(true));
        // The original is untouched.
        assert!(base.get("stream").is_none());
        // A non-object base keeps whatever it was.
        assert_eq!(with_extra(&json!(7), &json!({ "a": 1 })), json!(7));
    }

    /// A budget that ran out is reported in whole seconds — Python's budgets
    /// were integers.
    #[test]
    fn the_stall_message_names_the_budget_in_seconds() {
        assert_eq!(seconds_label(0.0), "0");
        assert_eq!(seconds_label(0.4), "0");
        assert_eq!(seconds_label(1.0), "1");
        assert_eq!(seconds_label(1.6), "2");
        assert!(stall_error(Duration::from_secs(90))
            .message()
            .contains("90"));
    }

    // ------------------------------------------------------------------
    // the connection test (`OpenAICompatEngine.test`, 3.5.8 / 3.6.6)
    // ------------------------------------------------------------------

    /// 3.5.8: a stopped local server is reported at once instead of hanging
    /// on a closed loopback port. Port 1 is outside the ephemeral range, so no
    /// parallel test's fixture can steal it the way a dropped listener's port
    /// can be.
    #[test]
    fn a_stopped_local_server_is_reported_without_a_request() {
        let mut engine = engine_at("http://127.0.0.1:1/v1", "m");
        let (ok, message) = engine.test().expect("not cancelled");
        assert!(!ok);
        assert!(message.contains(&msg("server_connect_failed")), "{message}");
        assert!(
            message.starts_with(&msg_fmt("test_fail", &[("detail", "")])),
            "{message}"
        );
    }

    /// The loopback probe finds a listener on either loopback family.
    #[test]
    fn the_loopback_probe_finds_a_listening_server() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        assert!(loopback_is_listening(&format!(
            "http://127.0.0.1:{addr}/v1"
        )));
        assert!(loopback_is_listening(&format!(
            "http://localhost:{addr}/v1"
        )));
        // A port nobody listens on: both families answer RST at once.
        assert!(!loopback_is_listening("http://127.0.0.1:1/v1"));
    }

    /// 3.6.6: the test sends exactly one request, and the reply has to be a
    /// JSON object.
    #[test]
    fn the_connection_test_accepts_a_json_object() {
        let fixture = serve(&[Scripted::sse(&sse_reply("{\"body_text\": \"OK\"}"))]);
        let mut engine = engine_at(&fixture.base_url, "m");
        let (ok, message) = engine.test().expect("not cancelled");
        assert!(ok, "{message}");
        assert!(message.contains("OK"), "{message}");
        // A loopback server gets the context-window hint appended.
        assert!(message.contains(&msg("test_local_hint")), "{message}");
        assert_eq!(fixture.requests().len(), 1);
        assert_eq!(
            fixture.bodies()[0]["response_format"],
            json!({ "type": "json_object" })
        );
    }

    /// A reply that is not a JSON object fails the structured-output check.
    #[test]
    fn the_connection_test_rejects_unstructured_output() {
        let fixture = serve(&[Scripted::sse(&sse_reply("just words"))]);
        let mut engine = engine_at(&fixture.base_url, "m");
        let (ok, message) = engine.test().expect("not cancelled");
        assert!(!ok);
        assert_eq!(message, msg("test_json_fail"));
    }

    /// A failing connection is reported through `test_fail`, never raised.
    #[test]
    fn the_connection_test_reports_a_failure_as_a_message() {
        let fixture = serve(&[Scripted::status(503, "UNAVAILABLE high demand")]);
        let mut engine = engine_at(&fixture.base_url, "m");
        let (ok, message) = engine.test().expect("not cancelled");
        assert!(!ok);
        assert!(message.contains(&msg("model_busy")), "{message}");
        assert!(!message.contains("high demand"), "{message}");
    }

    /// A cancel during the test is a cancel, not a failed connection. The
    /// fixture has to be *listening*, otherwise the loopback pre-probe returns
    /// before `generate` ever consults the cancel flag.
    #[test]
    fn a_cancel_propagates_out_of_the_connection_test() {
        let fixture = serve(&[Scripted::sse(&sse_reply("{\"body_text\": \"OK\"}"))]);
        let mut engine = engine_at(&fixture.base_url, "m");
        engine.base_mut().set_should_continue(Box::new(|| false));
        assert!(engine.test().unwrap_err().is_cancelled());
    }

    /// `OpenAiCompatEngine` is `Send`, so a `Box<dyn Engine>` can be moved to
    /// the GUI's worker thread.
    #[test]
    fn engine_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<OpenAiCompatEngine>();
        let boxed: Box<dyn Engine> = Box::new(engine_at("http://127.0.0.1:1/v1", "m"));
        std::thread::spawn(move || {
            let _ = boxed.provider_name();
        })
        .join()
        .expect("thread");
    }

    /// Every message key this engine renders exists in all three languages.
    #[test]
    fn message_keys_exist() {
        for key in [
            "model_not_set",
            "model_empty",
            "model_list_failed",
            "model_none_returned",
            "model_chat_not_identified",
            "server_connect_failed",
            "server_timeout",
            "server_stall",
            "server_error",
            "server_quota",
            "model_busy",
            "empty_response",
            "truncated_error",
            "test_ok",
            "test_fail",
            "test_json_fail",
            "test_local_hint",
        ] {
            assert!(crate::i18n::has_key(key), "{key}");
        }
    }
}
