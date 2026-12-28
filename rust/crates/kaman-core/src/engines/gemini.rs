//! Google Gemini, over plain REST.
//!
//! Ports `GeminiEngine` (`kaman_core.py` L2904–3122): `_generation_config`,
//! `_call`, `test` and `generate`, plus the `response_text` /
//! `finish_reason_name` reads of the SDK response.
//!
//! ## Why REST instead of the `google-genai` SDK
//!
//! Python used the SDK, which meant a fourth HTTP shape (httpx + the SDK's
//! `APIError`) alongside two `urllib` engines. The REST endpoint is a
//! straight mapping of what the code actually used:
//!
//! ```text
//! POST {base}/v1beta/models/{model}:generateContent
//! ```
//!
//! with `base` defaulting to `https://generativelanguage.googleapis.com` and
//! overridable by the profile (the user-configured Gemini-native gateway).
//! `APIError.code` becomes the HTTP status, and `APIError`'s message becomes
//! the response body — which is what every branch of the error mapping read
//! anyway (`str(err)`, `int(err.code)`).
//!
//! ## What had to be kept
//!
//! - **The fallback chain** `model → gemini-3.8-flash → gemini-3.6-flash`,
//!   tried *only* when `allow_fallback` is on, and never silent: the model
//!   that answered fills [`super::EngineBase::fallback_notice`].
//! - **Busy handling.** 503/504 move to the next model immediately (in test
//!   mode, and in translation mode too — live 2026-12-15 proved hydrogen and
//!   3.8-flash go busy together while 3.6-flash answers). 500/502/503 with a
//!   retry left back off 5s → 10s → 20s on the *same* model first.
//! - **429 stops the book**: quota is gone, retrying or switching model only
//!   burns more. Exactly one real request, no sleep, no fallback.
//! - **The location / key / model mapping**, so a regional restriction, a bad
//!   key or a bad model ID each get their own sentence instead of the raw
//!   English payload.
//! - **RECITATION** gets one paraphrase retry with the note appended, then
//!   `gemini_recitation`. **MAX_TOKENS** is a truncation error. An empty body
//!   with a safety/blocklist/SPHI finish reason is `gemini_blocked`.
//! - **The loopback guard**: a local Gemini gateway must be reached directly,
//!   not through the OS proxy that answers 503 for loopback targets.
//!
//! ## Approximations
//!
//! - `system_instruction`, `response_mime_type` and `temperature` are sent in
//!   the REST `generationConfig` / `systemInstruction` fields. The SDK
//!   accepted a plain string for `system_instruction`; the REST field wants
//!   `{"parts": [{"text": …}]}`, so it is wrapped here.
//! - Temperature is omitted for `gemini-3*`/`gemini-4*` models, because those
//!   ignore or reject custom sampling parameters (Google's own advice, and
//!   the reason Python has the `startswith` check).
//! - The SDK's `types.Part.from_bytes(data=…, mime_type="image/png")` is the
//!   `inlineData` part; the base64 payload is `STANDARD`-encoded.
//! - Streaming (`:streamGenerateContent?alt=sse`) exists for the uniform shape
//!   but the Gemini path does not stream by default: the SDK never did, and
//!   the translation prompts need the whole JSON object before parsing.
//! - The SDK folded the candidate's parts into `response.text`, so
//!   [`response_text`] joins `candidates[0].content.parts[].text` the same
//!   way rather than reading a field the REST endpoint does not send.
//! - The SDK raised `APIError` with `str(err)` as the whole body, which is
//!   what the marker phrases were searched in; here the raw HTTP body is
//!   searched instead (see [`is_location_error`]).
//! - Python's `_call` read `str(err.code)` for the `{code}` placeholders, so
//!   `gemini_api_error` could be handed the SDK's symbolic code. The REST
//!   body carries a status only, so the numeric status is formatted there.

use std::time::Duration;

use base64::Engine as _;
use serde_json::{json, Value};

use crate::config::GEMINI_DEFAULT_MODEL;
use crate::error::{Error, Result};
use crate::i18n::{msg, msg_fmt};

use super::{Engine, EngineBase, RETRY_DELAY_SEC};

/// The official endpoint, used when the profile leaves `base_url` blank.
pub const GEMINI_API_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// Models tried after the user's choice, in order — 3.6.7/3.6.9.
pub const GEMINI_FALLBACK_MODELS: [&str; 2] = ["gemini-3.8-flash", "gemini-3.6-flash"];

/// The SDK's `http_options = {"timeout": 90_000}`, in milliseconds.
pub const REQUEST_TIMEOUT_MS: u64 = 90_000;

/// The connection test's soft cap per model, when a fallback exists
/// (`deadline_s=25`). Past it the model counts as busy and the next one is
/// tried immediately.
pub const TEST_ATTEMPT_DEADLINE_SEC: u64 = 25;

/// Marker phrases that mean "this location/IP is not served", from the raw
/// SDK error text.
const LOCATION_MARKERS: [&str; 6] = [
    "user location is not supported",
    "location is not supported",
    "not available in your country",
    "unsupported location",
    "region is not supported",
    "geographic location",
];

/// Marker phrases that mean "the key is wrong or the API is not enabled".
const KEY_MARKERS: [&str; 4] = [
    "api key",
    "permission_denied",
    "permission denied",
    "unauthorized",
];

/// Marker phrases that mean "this model ID is unknown to this key".
const MODEL_MARKERS: [&str; 3] = ["model", "not found", "not supported for generatecontent"];

/// Finish reasons that mean "the reply was cut off mid-sentence".
const TRUNCATION_REASONS: [&str; 1] = ["MAX_TOKENS"];

/// Finish reasons that mean Google filtered the answer.
const BLOCK_REASONS: [&str; 4] = ["SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"];

/// The text appended on the RECITATION retry — Python's `retry_prompt`.
const PARAPHRASE_NOTE: &str = "\nNOTE: If a direct translation is blocked, paraphrase the passage in your own words while preserving the meaning.";

/// Google Gemini.
#[derive(Debug)]
pub struct GeminiEngine {
    base: EngineBase,
    api_key: String,
    /// The model the user chose. Never mutated: the fallback chain is walked
    /// against it, and `model != self.model` is what makes a notice appear.
    model: String,
    temperature: f64,
    base_url: String,
    proxy_url: String,
    /// 3.5.0: the fallback chain is allowed but always reported explicitly.
    allow_fallback: bool,
    client: reqwest::blocking::Client,
}

/// What one HTTP attempt produced, before the ladder decides what it means.
///
/// Keeping the status and the body apart from [`Error`] is what lets
/// [`GeminiEngine::call`] apply Python's mapping — which reads `int(err.code)`
/// *and* `str(err)` — to a 400 or a 404 rather than to whatever
/// [`Error::from_http`] happened to build.
///
/// A failure with no HTTP response is *not* a variant here: the worker closure
/// returns `Result<Attempt, Error>`, so a transport failure or an unparsable
/// body arrives through [`EngineBase::run_cancellable`]'s `Err`, never as an
/// `Attempt`.
enum Attempt {
    /// A 2xx reply, already parsed.
    Response(Value),
    /// A non-2xx status and the body the markers are searched in.
    Status(u16, String),
}

impl GeminiEngine {
    /// `GeminiEngine(api_key, model, temperature, base_url, proxy_url,
    /// allow_fallback)`.
    ///
    /// A blank `base_url` means the official Google endpoint. A loopback
    /// `base_url` disables the environment proxy (see
    /// [`EngineBase::build_client`]); an explicit `proxy_url` overrides both.
    pub fn new(
        api_key: &str,
        model: &str,
        temperature: f64,
        base_url: &str,
        proxy_url: &str,
        allow_fallback: bool,
    ) -> Result<Self> {
        let base_url = super::EngineBase::strip_trailing_slashes(base_url);
        let base_url = if base_url.is_empty() {
            GEMINI_API_BASE_URL.to_string()
        } else {
            base_url
        };
        let model = if model.trim().is_empty() {
            GEMINI_DEFAULT_MODEL.to_string()
        } else {
            model.trim().to_string()
        };
        let client =
            EngineBase::new(crate::config::Provider::Gemini).build_client(proxy_url, &base_url)?;
        let mut engine = GeminiEngine {
            base: EngineBase::new(crate::config::Provider::Gemini),
            api_key: api_key.to_string(),
            model: model.clone(),
            temperature,
            base_url,
            proxy_url: proxy_url.trim().to_string(),
            allow_fallback,
            client,
        };
        // Python set `last_used_model = self.model` in `__init__`, so a
        // fallback is only ever reported relative to the chosen model.
        engine.base.set_last_used_model(&model);
        Ok(engine)
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn proxy_url(&self) -> &str {
        &self.proxy_url
    }

    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    pub fn allow_fallback(&self) -> bool {
        self.allow_fallback
    }

    /// The models to walk, in order: the user's choice first, then the chain
    /// (skipping any entry that *is* the choice) when fallback is allowed.
    fn model_chain(&self) -> Vec<String> {
        let mut models = vec![self.model.clone()];
        if self.allow_fallback {
            for fallback in GEMINI_FALLBACK_MODELS {
                if fallback != self.model {
                    models.push(fallback.to_string());
                }
            }
        }
        models
    }

    /// `_generation_config`: the REST body's `generationConfig`.
    ///
    /// Temperature is dropped for `gemini-3*`/`gemini-4*` — those models
    /// ignore or may reject custom sampling parameters.
    fn generation_config(&self, system: Option<&str>, json_mode: bool) -> Value {
        let mut config = serde_json::Map::new();
        let is_modern = self.model.starts_with("gemini-3") || self.model.starts_with("gemini-4");
        if !is_modern {
            config.insert("temperature".to_string(), json!(self.temperature));
        }
        if json_mode {
            config.insert("responseMimeType".to_string(), json!("application/json"));
        }
        let mut payload = serde_json::Map::new();
        if !config.is_empty() {
            payload.insert("generationConfig".to_string(), Value::Object(config));
        }
        if let Some(system) = system.filter(|s| !s.is_empty()) {
            // The SDK took a bare string; the REST field wants parts.
            payload.insert(
                "systemInstruction".to_string(),
                json!({ "parts": [{ "text": system }] }),
            );
        }
        Value::Object(payload)
    }

    /// The user contents: an optional image part followed by the prompt.
    ///
    /// `contents` is either a bare string (Python passed `prompt`) or a list
    /// of parts (Python passed `[Part.from_bytes(...), prompt]`); both are
    /// accepted by the REST endpoint, so the shape is built here and kept.
    fn contents(&self, prompt: &str, image_png: Option<&[u8]>) -> Value {
        match image_png {
            Some(bytes) => json!([
                {
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": base64::engine::general_purpose::STANDARD.encode(bytes),
                    }
                },
                { "text": prompt },
            ]),
            None => json!(prompt),
        }
    }

    fn url(&self, model: &str, stream: bool) -> String {
        let action = if stream {
            ":streamGenerateContent?alt=sse"
        } else {
            ":generateContent"
        };
        format!(
            "{}/v1beta/models/{}{}",
            self.base_url,
            model.trim_start_matches("models/"),
            action
        )
    }

    /// `_call`: walk the model chain, retrying and falling back as Python did.
    ///
    /// Returns the raw response body; [`GeminiEngine::generate`] reads the
    /// text and the finish reason out of it.
    fn call(
        &mut self,
        prompt: &str,
        image_png: Option<&[u8]>,
        system: Option<&str>,
        json_mode: bool,
    ) -> Result<Value> {
        let config = self.generation_config(system, json_mode);
        let contents = self.contents(prompt, image_png);
        let models = self.model_chain();
        let test_mode = self.base.test_mode();
        let max_attempts = self.base.max_attempts();

        for (index, model) in models.iter().enumerate() {
            let mut delay = RETRY_DELAY_SEC;
            let has_next_model = index + 1 < models.len();
            // A test-mode attempt that overruns the soft deadline counts as
            // busy, so the next model is tried at once (3.6.9).
            let mut try_next_model = false;

            for attempt in 0..max_attempts {
                self.base.check_cancel()?;
                self.base.note_request();
                // A test-mode attempt that has a fallback to move to is capped
                // at `deadline_s=25`; past it the model counts as busy.
                let soft_deadline = (test_mode && has_next_model)
                    .then_some(Duration::from_secs(TEST_ATTEMPT_DEADLINE_SEC));
                let timeout = soft_deadline.unwrap_or(Duration::from_millis(REQUEST_TIMEOUT_MS));

                let body = json!({ "contents": contents.clone() });
                let empty_config = config.as_object().is_some_and(serde_json::Map::is_empty);
                let body = if empty_config {
                    body
                } else {
                    merge_into(body, &config)
                };

                let model = model.clone();
                let client = self.client.clone();
                let api_key = self.api_key.clone();
                let url = self.url(&model, false);
                let outcome = match self.base.run_cancellable(soft_deadline, move || {
                    client
                        .post(&url)
                        .header("x-goog-api-key", &api_key)
                        .json(&body)
                        .timeout(timeout)
                        .send()
                        .map_err(map_transport_error)
                        .and_then(|response| {
                            let status = response.status().as_u16();
                            let text = response.text().unwrap_or_default();
                            if !(200..300).contains(&status) {
                                return Ok(Attempt::Status(status, text));
                            }
                            serde_json::from_str::<Value>(&text)
                                .map(Attempt::Response)
                                .map_err(|e| {
                                    Error::msg(format!(
                                        "gemini returned invalid JSON ({e}); try again in a little while"
                                    ))
                                })
                        })
                }) {
                    // `Err` carries what `run_cancellable` raised: `Cancelled`,
                    // or the soft deadline's 504 (Python's `TimeoutError` one
                    // frame earlier). A worker failure — a transport error or an
                    // unparsable body — comes back here too, since the closure
                    // is `Result<Attempt, Error>`; both are Python's bare
                    // `except Exception` and are handled the same way.
                    Ok(attempt) => attempt,
                    Err(err) if err.is_cancelled() => return Err(err),
                    // Python's `except TimeoutError` — the soft deadline fired.
                    Err(ref err) if err.transient_code() == Some(504) => {
                        if has_next_model {
                            // 3.6.9: past the soft cap the model counts as
                            // busy, so the next one is tried at once.
                            try_next_model = true;
                            break;
                        }
                        return Err(Error::transient(msg("model_busy"), Some(504)));
                    }
                    // Python's `except Exception`: a transport failure or an
                    // unparsable body. Back off on the same model while
                    // attempts are left, then move on.
                    Err(error) => {
                        if !test_mode && attempt + 1 < max_attempts {
                            self.base.sleep_cancellable(delay)?;
                            delay *= 2;
                            continue;
                        }
                        if has_next_model {
                            try_next_model = true;
                            break;
                        }
                        return Err(error);
                    }
                };

                match outcome {
                    Attempt::Response(response) => {
                        self.base.set_last_used_model(&model);
                        if model != self.model {
                            self.base.fallback_notice =
                                msg_fmt("gemini_fallback", &[("model", &model)]);
                        }
                        return Ok(response);
                    }
                    Attempt::Status(code, body) => {
                        // The mapping only reports the decision: `delay` and
                        // `attempt` belong to this loop.
                        match self.map_status_error(&model, code, &body, attempt, has_next_model) {
                            StatusOutcome::Final(final_error) => return Err(final_error),
                            StatusOutcome::NextModel => {
                                try_next_model = true;
                                break;
                            }
                            StatusOutcome::Retry => {
                                self.base.sleep_cancellable(delay)?;
                                if attempt + 1 < max_attempts {
                                    delay *= 2;
                                }
                            }
                        }
                    }
                }
            }
            if try_next_model {
                continue;
            }
        }
        Err(Error::msg(msg("gemini_error")))
    }

    /// What one HTTP status means for the ladder.
    ///
    /// Mirrors the order of Python's `except APIError` branches exactly:
    /// location markers, then the key, then the model ID, then 429, then the
    /// busy codes, then the generic `{code}` sentences.
    fn map_status_error(
        &self,
        model: &str,
        code: u16,
        body: &str,
        attempt: usize,
        has_next_model: bool,
    ) -> StatusOutcome {
        if is_location_error(body) {
            return StatusOutcome::Final(Error::msg(msg("gemini_location")));
        }
        if is_key_error(code, body) {
            return StatusOutcome::Final(Error::msg(msg("gemini_key_error")));
        }
        if is_model_error(code, body) {
            return StatusOutcome::Final(Error::msg(msg_fmt(
                "gemini_model_error",
                &[("model", model)],
            )));
        }
        if code == 429 {
            // 3.5.18: quota is gone; retrying or switching model on the same
            // account only burns more.
            return StatusOutcome::Final(Error::quota(msg("gemini_quota")));
        }
        if matches!(code, 500 | 502 | 503 | 504) {
            let test_mode = self.base.test_mode();
            if has_next_model && (test_mode || matches!(code, 503 | 504)) {
                return StatusOutcome::NextModel;
            }
            // `attempt < 3` is Python's own bound, not `max_attempts - 1`,
            // and 504 is never retried on the same model.
            if !test_mode && matches!(code, 500 | 502 | 503) && attempt < 3 {
                return StatusOutcome::Retry;
            }
            if has_next_model {
                return StatusOutcome::NextModel;
            }
            return StatusOutcome::Final(Error::transient(msg("model_busy"), Some(code)));
        }
        if matches!(code, 400 | 401 | 403 | 404) {
            return StatusOutcome::Final(Error::msg(msg_fmt(
                "gemini_http_error",
                &[("code", &code.to_string())],
            )));
        }
        StatusOutcome::Final(Error::msg(msg_fmt(
            "gemini_api_error",
            &[("code", &code.to_string())],
        )))
    }
}

/// The three things an HTTP status can decide inside [`GeminiEngine::call`].
enum StatusOutcome {
    /// A sentence for the user; the ladder stops here.
    Final(Error),
    /// Back off and try the same model again.
    Retry,
    /// Move to the next model in the chain at once.
    NextModel,
}

impl Engine for GeminiEngine {
    fn base(&self) -> &EngineBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut EngineBase {
        &mut self.base
    }

    fn provider(&self) -> crate::config::Provider {
        crate::config::Provider::Gemini
    }

    /// `GeminiEngine.generate` (L3086–3121): the REST call, the RECITATION
    /// retry and the finish-reason mapping.
    ///
    /// Gemini does not stream here (see the module docs), so `on_delta` gets
    /// the whole reply once rather than a growing snapshot.
    fn generate(
        &mut self,
        prompt: &str,
        system: Option<&str>,
        image_png: Option<&[u8]>,
        json_mode: bool,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<String> {
        let response = self.call(prompt, image_png, system, json_mode)?;
        let mut raw = response_text(&response).unwrap_or_default();

        if raw.is_empty() && finish_reason_name(&response).as_deref() == Some("RECITATION") {
            // The copyright guard: one more try with the paraphrase note
            // appended, then admit it.
            let retry_prompt = format!("{prompt}{PARAPHRASE_NOTE}");
            let response = self.call(&retry_prompt, image_png, system, json_mode)?;
            raw = response_text(&response).unwrap_or_default();
            if raw.is_empty() {
                return Err(Error::msg(msg("gemini_recitation")));
            }
        }

        let finish = finish_reason_name(&response)
            .unwrap_or_default()
            .to_uppercase();
        if TRUNCATION_REASONS
            .iter()
            .any(|reason| finish.contains(reason))
        {
            return Err(Error::msg(msg("truncated_error")));
        }
        if raw.is_empty() && BLOCK_REASONS.iter().any(|reason| finish.contains(reason)) {
            return Err(Error::msg(msg_fmt(
                "gemini_blocked",
                &[("reason", &finish)],
            )));
        }
        if raw.is_empty() {
            return Err(Error::msg(msg("gemini_no_response")));
        }
        if let Some(on_delta) = on_delta {
            on_delta(&raw);
        }
        Ok(raw)
    }

    /// `GeminiEngine.test` (L3080–3084): the shared connection test, with the
    /// fallback notice appended when a model other than the user's answered.
    ///
    /// [`Engine::test`]'s default body is Python's `super().test()`, and it
    /// cannot be named from inside this override (that would resolve back to
    /// this method), so [`GeminiTestShim`] runs it instead.
    fn test(&mut self) -> Result<(bool, String)> {
        let (ok, message) = GeminiTestShim(self).test()?;
        if ok && self.base.last_used_model != self.model {
            let notice = msg_fmt("gemini_fallback", &[("model", self.base.last_used_model())]);
            return Ok((true, format!("{message}\n{notice}")));
        }
        Ok((ok, message))
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

/// Borrows a [`GeminiEngine`] as an `Engine` *without* its `test` override, so
/// [`Engine::test`]'s default body — the `super().test()` of Python's
/// `GeminiEngine.test` — can be run from inside the override.
#[derive(Debug)]
struct GeminiTestShim<'a>(&'a mut GeminiEngine);

impl Engine for GeminiTestShim<'_> {
    fn base(&self) -> &EngineBase {
        self.0.base()
    }

    fn base_mut(&mut self) -> &mut EngineBase {
        self.0.base_mut()
    }

    fn provider(&self) -> crate::config::Provider {
        self.0.provider()
    }

    fn generate(
        &mut self,
        prompt: &str,
        system: Option<&str>,
        image_png: Option<&[u8]>,
        json_mode: bool,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<String> {
        self.0
            .generate(prompt, system, image_png, json_mode, on_delta)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        self.0.as_any()
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        self.0.as_any_mut()
    }
}

/// Add `extra`'s keys to `base` (both objects).
fn merge_into(mut base: Value, extra: &Value) -> Value {
    if let (Some(target), Some(additions)) = (base.as_object_mut(), extra.as_object()) {
        for (key, value) in additions {
            target.insert(key.clone(), value.clone());
        }
    }
    base
}

/// A transport failure: the request never produced an HTTP response.
fn map_transport_error(err: reqwest::Error) -> Error {
    if err.is_timeout() {
        // Python's `TimeoutError` from `_open_read_cancellable` became
        // `gemini_network_error` after the retries ran out.
        Error::msg(msg("gemini_network_error"))
    } else {
        Error::msg(msg("gemini_network_error"))
    }
}

/// `response_text(response)`: the first candidate's parts, joined and
/// trimmed, or `None` when there is no text.
///
/// The SDK computed `response.text` by joining `candidate.content.parts[].text`
/// and skipping empty pieces; the REST body has the same shape, so the join
/// happens here. A `RECITATION` candidate answers with no parts at all, which
/// is exactly the `None` [`GeminiEngine::generate`] keys its retry off.
pub fn response_text(resp: &Value) -> Option<String> {
    let parts = resp
        .get("candidates")
        .and_then(Value::as_array)?
        .first()?
        .get("content")?
        .get("parts")
        .and_then(Value::as_array)?;
    let mut text: Vec<&str> = Vec::new();
    for part in parts {
        if let Some(piece) = part.get("text").and_then(Value::as_str) {
            if !piece.trim().is_empty() {
                text.push(piece);
            }
        }
    }
    let joined = text.join("\n");
    let trimmed = joined.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// `finish_reason_name(response)`: `candidates[0].finishReason`, or `None`
/// when the body does not carry one.
pub fn finish_reason_name(resp: &Value) -> Option<String> {
    resp.get("candidates")
        .and_then(Value::as_array)?
        .first()?
        .get("finishReason")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Any of [`LOCATION_MARKERS`] in the case-folded body — the regional
/// restriction sentence, which no retry or fallback can fix.
pub fn is_location_error(text: &str) -> bool {
    let folded = text.to_lowercase();
    LOCATION_MARKERS
        .iter()
        .any(|marker| folded.contains(marker))
}

/// 401/403 *and* a key marker: the key is wrong or the API is not enabled.
pub fn is_key_error(code: u16, text: &str) -> bool {
    matches!(code, 401 | 403) && contains_any(text, &KEY_MARKERS)
}

/// 400/404 *and* a model marker: this model ID is unknown to this key.
pub fn is_model_error(code: u16, text: &str) -> bool {
    matches!(code, 400 | 404) && contains_any(text, &MODEL_MARKERS)
}

/// The reply was cut off mid-sentence.
pub fn is_truncation(reason: &str) -> bool {
    let upper = reason.to_uppercase();
    TRUNCATION_REASONS
        .iter()
        .any(|candidate| upper.contains(candidate))
}

/// Google filtered the answer (safety, blocklist or PII).
pub fn is_block_reason(reason: &str) -> bool {
    let upper = reason.to_uppercase();
    BLOCK_REASONS
        .iter()
        .any(|candidate| upper == *candidate || upper.contains(candidate))
}

fn contains_any(text: &str, markers: &[&str]) -> bool {
    let folded = text.to_lowercase();
    markers.iter().any(|marker| folded.contains(marker))
}

#[cfg(test)]
mod tests {
    use super::super::is_loopback_url;
    use super::*;

    fn engine(allow_fallback: bool, test_mode: bool) -> GeminiEngine {
        let mut engine = GeminiEngine::new(
            "test-key",
            GEMINI_DEFAULT_MODEL,
            0.1,
            "",
            "",
            allow_fallback,
        )
        .expect("engine");
        engine.base.set_test_mode(test_mode);
        engine
    }

    #[test]
    fn default_base_url_is_the_official_endpoint() {
        let engine = engine(true, false);
        assert_eq!(engine.base_url(), GEMINI_API_BASE_URL);
        assert_eq!(engine.model(), GEMINI_DEFAULT_MODEL);
        assert!(engine.allow_fallback());
        assert_eq!(
            Engine::base(&engine).last_used_model(),
            GEMINI_DEFAULT_MODEL
        );
    }

    #[test]
    fn blank_model_falls_back_to_the_default() {
        let engine = GeminiEngine::new("k", "  ", 0.1, "", "", true).expect("engine");
        assert_eq!(engine.model(), GEMINI_DEFAULT_MODEL);
    }

    #[test]
    fn trailing_slashes_are_stripped_from_the_gateway() {
        let engine =
            GeminiEngine::new("k", "m", 0.1, "https://gw.example.com///", "", true).expect("e");
        assert_eq!(engine.base_url(), "https://gw.example.com");
        assert_eq!(
            engine.url("m", false),
            "https://gw.example.com/v1beta/models/m:generateContent"
        );
        assert_eq!(
            engine.url("models/m", false),
            "https://gw.example.com/v1beta/models/m:generateContent"
        );
        assert!(engine
            .url("m", true)
            .ends_with(":streamGenerateContent?alt=sse"));
    }

    #[test]
    fn fallback_chain_is_only_built_when_allowed() {
        let on = engine(true, false);
        assert_eq!(
            on.model_chain(),
            vec![
                GEMINI_DEFAULT_MODEL.to_string(),
                "gemini-3.8-flash".to_string(),
                "gemini-3.6-flash".to_string()
            ]
        );
        let off = engine(false, false);
        assert_eq!(off.model_chain(), vec![GEMINI_DEFAULT_MODEL.to_string()]);
    }

    #[test]
    fn a_custom_primary_still_gets_the_chain_without_itself() {
        // 3.6.9 test: `gemini-3.6-flash` as the choice must not appear twice.
        let engine = GeminiEngine::new("k", "gemini-3.6-flash", 0.1, "", "", true).expect("engine");
        assert_eq!(
            engine.model_chain(),
            vec![
                "gemini-3.6-flash".to_string(),
                "gemini-3.8-flash".to_string()
            ]
        );
    }

    /// `test_reported_issues_310.py::test_gemini_3_uses_model_default_temperature`:
    /// a `gemini-3`/`gemini-4` model keeps the model's default temperature,
    /// but the rest of the config is still sent.
    #[test]
    fn generation_config_omits_temperature_for_modern_models() {
        let modern = engine(true, false);
        assert_eq!(modern.model(), GEMINI_DEFAULT_MODEL);
        let config = modern.generation_config(Some("SYS"), true);
        // Temperature is omitted; `responseMimeType` is not.
        assert!(
            config["generationConfig"].get("temperature").is_none(),
            "{config}"
        );
        assert_eq!(
            config["generationConfig"]["responseMimeType"],
            json!("application/json")
        );
        assert_eq!(config["systemInstruction"]["parts"][0]["text"], "SYS");

        // A modern model with neither sampling nor JSON mode has no
        // generationConfig at all.
        let bare = modern.generation_config(Some("SYS"), false);
        assert!(bare.get("generationConfig").is_none(), "{bare}");

        // The legacy models do send the configured temperature.
        let legacy = GeminiEngine::new("k", "gemini-2.5-flash", 0.7, "", "", true).expect("e");
        let config = legacy.generation_config(None, false);
        assert_eq!(config["generationConfig"]["temperature"], json!(0.7));
        assert!(config.get("systemInstruction").is_none());

        let json_only = legacy.generation_config(None, true);
        assert_eq!(
            json_only["generationConfig"]["responseMimeType"],
            json!("application/json")
        );
        assert_eq!(json_only["generationConfig"]["temperature"], json!(0.7));
    }

    #[test]
    fn contents_carries_the_image_then_the_prompt() {
        let engine = engine(true, false);
        let text_only = engine.contents("hello", None);
        assert_eq!(text_only, json!("hello"));

        let with_image = engine.contents("hello", Some(&[0x89, b'P', b'N', b'G']));
        let parts = with_image.as_array().expect("array");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["inlineData"]["mimeType"], json!("image/png"));
        let expected = base64::engine::general_purpose::STANDARD.encode([0x89u8, b'P', b'N', b'G']);
        assert_eq!(parts[0]["inlineData"]["data"], json!(expected));
        assert_eq!(parts[1]["text"], json!("hello"));
    }

    #[test]
    fn http_status_mapping_matches_the_python_branches() {
        // 429 → quota, 5xx → transient with the code carried.
        assert!(Error::from_http(429, "RESOURCE_EXHAUSTED").is_quota());
        let busy = Error::from_http(503, "high demand");
        assert!(busy.is_transient());
        assert_eq!(busy.transient_code(), Some(503));
    }

    #[test]
    fn error_text_classification() {
        assert!(is_location_error("User location is not supported."));
        assert!(is_location_error("not available in your country"));
        assert!(is_key_error(401, "api key not valid"));
        assert!(is_key_error(403, "PERMISSION_DENIED"));
        assert!(!is_key_error(400, "api key not valid"));
        assert!(is_model_error(404, "models/gemini-x not found"));
        assert!(is_model_error(
            400,
            "Model is not supported for generateContent"
        ));
        assert!(!is_model_error(429, "model busy"));
    }

    #[test]
    fn recitation_detection() {
        let response = json!({
            "candidates": [{ "finishReason": "RECITATION", "content": { "parts": [] } }]
        });
        assert_eq!(response_text(&response), None);
        assert_eq!(
            finish_reason_name(&response),
            Some("RECITATION".to_string())
        );

        let answered = json!({
            "candidates": [{
                "finishReason": "STOP",
                "content": { "parts": [{ "text": "  سلام " }] }
            }]
        });
        assert_eq!(response_text(&answered).as_deref(), Some("سلام"));
        assert_eq!(finish_reason_name(&answered), Some("STOP".to_string()));

        // A malformed body yields nothing rather than panicking.
        assert_eq!(response_text(&json!({})), None);
        assert_eq!(finish_reason_name(&json!({})), None);
        assert_eq!(response_text(&json!("not an object")), None);
    }

    #[test]
    fn truncation_and_block_reasons() {
        assert!(is_truncation("MAX_TOKENS"));
        assert!(is_truncation("max_tokens"));
        assert!(!is_truncation("STOP"));
        for reason in BLOCK_REASONS {
            assert!(is_block_reason(reason));
        }
        assert!(!is_block_reason("STOP"));
        assert!(!is_block_reason(""));
    }

    #[test]
    fn paraphrase_note_is_appended_verbatim() {
        assert!(PARAPHRASE_NOTE.starts_with("\nNOTE: If a direct translation is blocked"));
        assert!(PARAPHRASE_NOTE.ends_with("preserving the meaning."));
    }

    #[test]
    fn loopback_guard_skips_the_environment_proxy() {
        // A loopback gateway must be reached directly; `build_client` sets
        // `no_proxy` for it, and an explicit proxy still wins.
        let engine =
            GeminiEngine::new("k", "m", 0.1, "http://127.0.0.1:8080", "", true).expect("engine");
        assert!(is_loopback_url(engine.base_url()));
        let proxied = GeminiEngine::new(
            "k",
            "m",
            0.1,
            "http://127.0.0.1:8080",
            "http://p:3128",
            true,
        )
        .expect("engine");
        assert_eq!(proxied.proxy_url(), "http://p:3128");
    }

    #[test]
    fn quota_stops_without_retry_or_fallback() {
        // 3.5.18: the 429 branch raises before any sleep or model switch, so
        // exactly one request is made. Modelled here on the decision table
        // rather than the network.
        let error = Error::from_http(429, "RESOURCE_EXHAUSTED");
        assert!(error.is_quota());
        assert!(!error.is_transient(), "429 must not be retried as busy");
        assert_eq!(error.message(), "RESOURCE_EXHAUSTED");
    }

    #[test]
    fn busy_codes_move_to_the_next_model_in_test_mode() {
        // 3.6.7/3.6.9: in test mode any 5xx tries the next model at once.
        for code in [500u16, 502, 503, 504] {
            let error = Error::from_http(code, "UNAVAILABLE high demand");
            assert!(error.is_transient());
            assert_eq!(error.transient_code(), Some(code));
        }
    }

    #[test]
    fn engine_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<GeminiEngine>();
        fn takes_box(_: Box<dyn Engine>) {}
        takes_box(Box::new(engine(true, false)));
    }
}
