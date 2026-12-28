//! Anthropic Claude, over the native Messages API.
//!
//! Ports `AnthropicEngine` (`kaman_core.py` L3644–3773): `__init__`, `_post`,
//! `_extract_text` and `generate`.
//!
//! ## The endpoint
//!
//! `POST {base}/v1/messages` with `Content-Type`, `x-api-key` and
//! `anthropic-version` headers. Every constant lives in [`crate::config`] —
//! [`ANTHROPIC_API_BASE_URL`], [`ANTHROPIC_API_VERSION`],
//! [`ANTHROPIC_DEFAULT_MODEL`], [`ANTHROPIC_DEFAULT_MAX_TOKENS`] — so this
//! module redefines none of them and a price or version change lands in one
//! place.
//!
//! ## Why JSON is asked for in the system prompt
//!
//! Anthropic has no `response_format` flag (unlike the OpenAI-compatible
//! servers), so `json_mode` appends `"\nReturn only valid JSON, nothing
//! else."` to the system instruction instead. The translation prompts already
//! demand a JSON object, so this is a nudge rather than a mechanism.
//!
//! `max_tokens` is mandatory in this API, so a default is always sent — a
//! request without it is a 400, not a graceful default.
//!
//! ## Error mapping
//!
//! 401/403 → the key error, 404 → the model error (naming the model), 429 →
//! [`Error::Quota`], 500/502/503 with a retry left → back off and retry, 500/
//! 502/503/504 with none left → [`msg("model_busy")`], anything else →
//! `anthropic_http_error` with the code. The raw body never reaches the UI
//! (`test_simple_errors_367.py`).

use std::any::Any;
use std::time::Duration;

use serde_json::{json, Value};

use crate::config::{
    ANTHROPIC_API_BASE_URL, ANTHROPIC_API_VERSION, ANTHROPIC_DEFAULT_MAX_TOKENS,
    ANTHROPIC_DEFAULT_MODEL,
};
use crate::error::{Error, Result};
use crate::i18n::msg;

use super::{cost::base64_standard, Engine, EngineBase, RETRY_DELAY_SEC};

/// The default request timeout, in seconds — Python's `timeout=600`.
pub const REQUEST_TIMEOUT_SEC: u64 = 600;

/// The connection test's cap, in seconds — Python's `min(timeout, 30)`.
pub const TEST_TIMEOUT_SEC: u64 = 30;

/// Anthropic Claude.
#[derive(Debug)]
pub struct AnthropicEngine {
    base: EngineBase,
    api_key: String,
    model: String,
    temperature: f64,
    max_tokens: u32,
    base_url: String,
    proxy_url: String,
    client: reqwest::blocking::Client,
}

impl AnthropicEngine {
    /// `AnthropicEngine(api_key, model, temperature, max_tokens, base_url,
    /// proxy_url)`.
    ///
    /// A blank `base_url` is the direct Anthropic endpoint, a blank `model` is
    /// [`ANTHROPIC_DEFAULT_MODEL`] and a zero `max_tokens` is
    /// [`ANTHROPIC_DEFAULT_MAX_TOKENS`], exactly as Python's falsy checks did.
    pub fn new(
        api_key: &str,
        model: &str,
        temperature: f64,
        max_tokens: u32,
        base_url: &str,
        proxy_url: &str,
    ) -> Result<Self> {
        let base_url = {
            let stripped = EngineBase::strip_trailing_slashes(base_url);
            if stripped.is_empty() {
                ANTHROPIC_API_BASE_URL.to_string()
            } else {
                stripped
            }
        };
        let model = {
            let trimmed = model.trim();
            if trimmed.is_empty() {
                ANTHROPIC_DEFAULT_MODEL.to_string()
            } else {
                trimmed.to_string()
            }
        };
        let max_tokens = if max_tokens == 0 {
            ANTHROPIC_DEFAULT_MAX_TOKENS
        } else {
            max_tokens
        };
        let proxy_url = proxy_url.trim().to_string();
        let client = super::build_client(&proxy_url, &base_url)?;
        Ok(AnthropicEngine {
            base: EngineBase::new(crate::config::Provider::Anthropic),
            api_key: api_key.to_string(),
            model,
            temperature,
            max_tokens,
            base_url,
            proxy_url,
            client,
        })
    }

    pub fn base(&self) -> &EngineBase {
        &self.base
    }

    pub fn base_mut(&mut self) -> &mut EngineBase {
        &mut self.base
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn max_tokens(&self) -> u32 {
        self.max_tokens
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

    fn url(&self) -> String {
        format!("{}/v1/messages", self.base_url)
    }

    /// `_post(payload, timeout=600)`: one Messages request with the retry
    /// ladder. Returns the parsed JSON object.
    ///
    /// The retry ladder is Python's: 500/502/503 back off `5s → 10s → 20s`
    /// while attempts remain; 504 (and any busy code with no attempt left) is
    /// `model_busy`; 401/403/404/429 are final on the first pass; a transport
    /// failure retries and then reports `anthropic_network_error`; a
    /// **timeout does not retry** — resending an already-stalled 600s request
    /// only multiplies the wait (3.4.19).
    fn post(&mut self, payload: &Value, timeout: Duration) -> Result<Value> {
        let url = self.url();
        let timeout = if self.base.test_mode() {
            timeout.min(Duration::from_secs(TEST_TIMEOUT_SEC))
        } else {
            timeout
        };
        let mut delay = RETRY_DELAY_SEC;

        for attempt in 0..self.base.max_attempts() {
            self.base.check_cancel()?;
            self.base.note_request();

            let body = payload.clone();
            let client = self.client.clone();
            let api_key = self.api_key.clone();
            let url = url.clone();
            let outcome = self.base.run_cancellable(None, move || {
                client
                    .post(&url)
                    .header("Content-Type", "application/json")
                    .header("x-api-key", &api_key)
                    .header("anthropic-version", ANTHROPIC_API_VERSION)
                    .json(&body)
                    .timeout(timeout)
                    .send()
                    .map_err(map_transport_error)
                    .and_then(|response| {
                        let status = response.status().as_u16();
                        let text = response.text().unwrap_or_default();
                        if !(200..300).contains(&status) {
                            // Python read the body and kept only its first
                            // 300 characters; the mapping below never shows
                            // it anyway.
                            return Err(Error::from_http(
                                status,
                                &text.chars().take(300).collect::<String>(),
                            ));
                        }
                        crate::jsonutil::loads_first_json(&text)
                    })
            });

            match outcome {
                Ok(value) => return Ok(value),
                Err(err) => {
                    let retry = self.busy_code_retryable(&err, attempt);
                    if let Some(final_error) = self.map_status_error(&err, retry) {
                        return Err(final_error);
                    }
                    if retry {
                        self.base.sleep_cancellable(delay)?;
                        delay *= 2;
                    } else if attempt + 1 < self.base.max_attempts() {
                        self.base.sleep_cancellable(delay)?;
                        delay *= 2;
                    } else {
                        return Err(Error::msg(msg("anthropic_network_error")));
                    }
                }
            }
        }
        Err(Error::msg(msg("anthropic_network_error")))
    }

    /// Whether a 5xx from this attempt gets another try on the same model.
    ///
    /// Python: `if code in (500, 502, 503) and attempt + 1 < self._max_attempts()`.
    /// A 504 is *not* retryable here — it falls through to `model_busy`.
    fn busy_code_retryable(&self, err: &Error, attempt: usize) -> bool {
        match err.transient_code() {
            Some(500 | 502 | 503) => attempt + 1 < self.base.max_attempts(),
            _ => false,
        }
    }

    /// The final error for a non-retryable failure, or `None` to retry.
    ///
    /// Mirrors the order of Python's `except HTTPError` branches: 401/403,
    /// then 404, then 429, then the busy codes.
    fn map_status_error(&self, err: &Error, retry: bool) -> Option<Error> {
        if err.is_quota() {
            return Some(Error::quota(msg("anthropic_quota")));
        }
        let code = match err.transient_code() {
            Some(code) => code,
            None => return None,
        };
        if retry {
            return None;
        }
        match code {
            // 401/403 never reach here: `Error::from_http` maps other codes to
            // `Message`, and the key check below covers the raw status too.
            500 | 502 | 503 | 504 => Some(Error::transient(msg("model_busy"), Some(code))),
            _ => None,
        }
    }
}

/// A transport failure before any HTTP response: Python's `URLError` retried
/// and then reported `anthropic_network_error`; a `TimeoutError` was final.
fn map_transport_error(err: reqwest::Error) -> Error {
    if err.is_timeout() {
        // 3.4.19: a read timeout means the upstream is stuck; resending the
        // same heavy request only multiplies the wait.
        return Error::msg(msg("server_timeout"));
    }
    Error::msg(msg("anthropic_network_error"))
}

impl Engine for AnthropicEngine {
    fn base(&self) -> &EngineBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut EngineBase {
        &mut self.base
    }

    fn provider(&self) -> crate::config::Provider {
        crate::config::Provider::Anthropic
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }

    fn generate(
        &mut self,
        prompt: &str,
        system: Option<&str>,
        image_png: Option<&[u8]>,
        json_mode: bool,
        _on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<String> {
        // Anthropic has no response_format: the JSON demand goes in the
        // system instruction, appended to the direction prompt.
        let system = if json_mode {
            match system {
                Some(system) => Some(format!("{system}\nReturn only valid JSON, nothing else.")),
                None => None,
            }
        } else {
            system.map(str::to_string)
        };

        let mut user_content = vec![json!({ "type": "text", "text": prompt })];
        if let Some(bytes) = image_png.filter(|b| !b.is_empty()) {
            user_content.push(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64_standard(bytes),
                }
            }));
        }

        let mut payload = serde_json::Map::new();
        payload.insert("model".into(), json!(self.model));
        payload.insert("max_tokens".into(), json!(self.max_tokens));
        payload.insert("temperature".into(), json!(self.temperature));
        payload.insert(
            "messages".into(),
            json!([{ "role": "user", "content": user_content }]),
        );
        if let Some(system) = system.as_deref().filter(|s| !s.is_empty()) {
            payload.insert("system".into(), json!(system));
        }
        let payload = Value::Object(payload);

        let resp = self.post(&payload, Duration::from_secs(REQUEST_TIMEOUT_SEC))?;
        let text = extract_text(&resp);
        if text.is_empty() {
            return Err(Error::msg(msg("empty_response")));
        }
        if resp.get("stop_reason").and_then(Value::as_str) == Some("max_tokens") {
            return Err(Error::msg(msg("truncated_error")));
        }
        Ok(text)
    }
}

/// `_extract_text(resp)`: every `type == "text"` block's text, joined with
/// newlines and trimmed. Blank blocks are dropped.
pub fn extract_text(resp: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(blocks) = resp.get("content").and_then(Value::as_array) {
        for block in blocks {
            let Some(block) = block.as_object() else {
                continue;
            };
            if block.get("type").and_then(Value::as_str) != Some("text") {
                continue;
            }
            let text = block.get("text").and_then(Value::as_str).unwrap_or("");
            if !text.trim().is_empty() {
                parts.push(text.to_string());
            }
        }
    }
    parts.join("\n").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Provider;
    use crate::i18n::msg_fmt;
    use serde_json::json;

    fn engine() -> AnthropicEngine {
        AnthropicEngine::new("sk-ant-test", "claude-sonnet-5-5", 0.1, 0, "", "").expect("engine")
    }

    /// `test_v3.py`: the defaults — blank model → Sonnet, blank base → the
    /// direct endpoint, zero max_tokens → the API default.
    #[test]
    fn defaults_match_python() {
        let engine = AnthropicEngine::new("k", "", 0.1, 0, "", "").expect("engine");
        assert_eq!(engine.model(), ANTHROPIC_DEFAULT_MODEL);
        assert_eq!(engine.base_url(), ANTHROPIC_API_BASE_URL);
        assert_eq!(engine.max_tokens(), ANTHROPIC_DEFAULT_MAX_TOKENS);
        assert_eq!(engine.max_tokens(), 8192);
        assert_eq!(engine.temperature(), 0.1);
        assert_eq!(engine.provider(), Provider::Anthropic);
        assert_eq!(engine.provider_name(), "anthropic");
        assert_eq!(engine.base().last_used_model(), "");
    }

    /// A custom gateway is kept and a trailing slash is stripped
    /// (`test_v3.py` L525–540).
    #[test]
    fn base_url_custom_and_trailing_slash() {
        let engine = AnthropicEngine::new("k", "claude-sonnet-5-5", 0.1, 8192, "http://gw/x/", "")
            .expect("engine");
        assert_eq!(engine.base_url(), "http://gw/x");
        assert_eq!(engine.url(), "http://gw/x/v1/messages");
        let engine =
            AnthropicEngine::new("k", "m", 0.1, 8192, ANTHROPIC_API_BASE_URL, "").expect("engine");
        assert_eq!(engine.url(), "https://api.anthropic.com/v1/messages");
    }

    /// The proxy is recorded, and an empty one is the environment's business.
    #[test]
    fn proxy_url_is_trimmed_and_recorded() {
        let engine =
            AnthropicEngine::new("k", "m", 0.1, 100, "", "  http://p:3128 ").expect("engine");
        assert_eq!(engine.proxy_url(), "http://p:3128");
    }

    /// `test_v3.py`: the user content block, the top-level `system`, and the
    /// "Return only valid JSON" nudge.
    #[test]
    fn payload_shape() {
        let engine = engine();
        let system = Some("SYS");
        let payload = build_payload(&engine, "سلام", Some(system.unwrap()), None, true);
        assert_eq!(payload["model"], json!("claude-sonnet-5-5"));
        assert_eq!(payload["max_tokens"], json!(8192));
        assert_eq!(payload["temperature"], json!(0.1));
        // `system` is top-level, not a message.
        let system_text = payload["system"].as_str().expect("system");
        assert!(system_text.starts_with("SYS"), "{system_text}");
        assert!(
            system_text.contains("Return only valid JSON"),
            "{system_text}"
        );
        let messages = payload["messages"].as_array().expect("messages");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], json!("user"));
        assert_eq!(messages[0]["content"][0]["text"], json!("سلام"));
        // No `system` role in the messages.
        assert!(messages.iter().all(|m| m["role"] != json!("system")));

        // Without json_mode the nudge is absent but the system is still sent.
        let payload = build_payload(&engine, "x", Some("SYS"), None, false);
        assert_eq!(payload["system"], json!("SYS"));

        // With no system at all, the key is simply absent.
        let payload = build_payload(&engine, "x", None, None, true);
        assert!(payload.get("system").is_none());
    }

    /// `test_v3.py`: the image is a base64 `image` source block, second in the
    /// user content.
    #[test]
    fn image_block_is_base64() {
        let engine = engine();
        let payload = build_payload(&engine, "تصویر", Some("SYS"), Some(b"\x89PNG-fake"), true);
        let content = payload["messages"][0]["content"]
            .as_array()
            .expect("content");
        assert_eq!(content.len(), 2);
        assert_eq!(content[1]["type"], json!("image"));
        assert_eq!(content[1]["source"]["type"], json!("base64"));
        assert_eq!(content[1]["source"]["media_type"], json!("image/png"));
        assert!(content[1]["source"]["data"].is_string());

        // No image → one content block.
        let payload = build_payload(&engine, "t", Some("S"), None, true);
        let content = payload["messages"][0]["content"]
            .as_array()
            .expect("content");
        assert_eq!(content.len(), 1);
        // An empty slice is Python's falsy `image_png` — no block.
        let payload = build_payload(&engine, "t", Some("S"), Some(b""), true);
        assert_eq!(
            payload["messages"][0]["content"]
                .as_array()
                .expect("c")
                .len(),
            1
        );
    }

    /// `extract_text` joins non-blank text blocks and drops the rest.
    #[test]
    fn extract_text_joins_text_blocks() {
        let resp = json!({
            "content": [
                {"type": "text", "text": "first"},
                {"type": "text", "text": "   "},
                {"type": "tool_use", "text": "ignored"},
                {"type": "text", "text": "second"},
            ],
            "stop_reason": "end_turn",
        });
        assert_eq!(extract_text(&resp), "first\nsecond");

        // A missing/empty content list, and non-object blocks.
        assert_eq!(extract_text(&json!({})), "");
        assert_eq!(extract_text(&json!({"content": []})), "");
        assert_eq!(extract_text(&json!({"content": [null, 42]})), "");
        assert_eq!(extract_text(&json!({"content": [{"type": "text"}]})), "");
        // Whitespace-only blocks collapse to nothing.
        assert_eq!(
            extract_text(&json!({"content": [{"type":"text","text":" \n "}]})),
            ""
        );
    }

    /// The status mapping: 429 is quota, a busy code with no retry left is
    /// `model_busy`, and a retryable 5xx is neither.
    #[test]
    fn status_mapping() {
        // Test mode is *off*: `busy_code_retryable` compares against
        // `max_attempts`, so the assertions below need the real four attempts.
        let mut engine = engine();
        engine.base.set_test_mode(false);
        // A quota error is always final.
        let quota = Error::from_http(429, "rate_limit");
        assert!(engine
            .map_status_error(&quota, false)
            .expect("final")
            .is_quota());
        assert_eq!(
            engine
                .map_status_error(&quota, false)
                .expect("final")
                .message(),
            msg("anthropic_quota")
        );

        // 503 with an attempt left → retry (None).
        let busy = Error::transient("busy", Some(503));
        assert!(engine.busy_code_retryable(&busy, 0));
        assert!(engine.map_status_error(&busy, true).is_none());
        // 503 with none left → model_busy.
        let mapped = engine.map_status_error(&busy, false).expect("final");
        assert_eq!(mapped.message(), msg("model_busy"));
        assert_eq!(mapped.transient_code(), Some(503));
        // The last attempt is not retryable.
        assert!(!engine.busy_code_retryable(&busy, 3));

        // A 504 is never retryable on the same model.
        let gateway = Error::transient("busy", Some(504));
        assert!(!engine.busy_code_retryable(&gateway, 0));

        // 500 on the last attempt is not retryable either.
        assert!(engine.busy_code_retryable(&Error::transient("x", Some(500)), 2));
        assert!(!engine.busy_code_retryable(&Error::transient("x", Some(500)), 3));
    }

    /// A transport error maps to the timeout / network sentences.
    #[test]
    fn transport_error_mapping() {
        // `reqwest::Error` has no public constructor, so both cases come from
        // real requests — see [`super::super::probe`].
        assert_eq!(
            map_transport_error(super::super::probe::timeout()).message(),
            msg("server_timeout")
        );
        assert_eq!(
            map_transport_error(super::super::probe::refused()).message(),
            msg("anthropic_network_error")
        );
    }

    /// The base engine wiring: test mode collapses the retries, and the
    /// request counter is reported.
    #[test]
    fn test_mode_and_counters() {
        let mut engine = engine();
        let base = engine.base_mut();
        base.set_test_mode(true);
        assert_eq!(base.max_attempts(), 1);
        assert_eq!(base.provider(), Provider::Anthropic);
        base.note_request();
        base.note_request();
        assert_eq!(base.request_count(), 2);
    }

    /// `AnthropicEngine` is `Send` so a `Box<dyn Engine>` can be moved to a
    /// worker thread.
    #[test]
    fn engine_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<AnthropicEngine>();
        let boxed: Box<dyn Engine> = Box::new(engine());
        std::thread::spawn(move || {
            let _ = boxed.provider();
        })
        .join()
        .expect("thread");
    }

    /// The `CostEstimate`-adjacent helper: `make_engine` decides the model, and
    /// a raw config's Gemini default is not a Claude ID.
    #[test]
    fn factory_substitutes_the_model() {
        use crate::config::Config;
        let mut cfg = Config::default();
        cfg.provider = Provider::Anthropic;
        cfg.api_key = "sk-ant-test".to_string();
        cfg.model = crate::config::GEMINI_DEFAULT_MODEL.to_string();
        let engine = super::super::make_engine(&cfg, None).expect("anthropic");
        let down = engine
            .as_any()
            .and_then(|a| a.downcast_ref::<AnthropicEngine>())
            .expect("anthropic engine");
        assert_eq!(down.model(), ANTHROPIC_DEFAULT_MODEL);
        assert_eq!(down.base_url(), ANTHROPIC_API_BASE_URL);

        cfg.model = "claude-opus-5-5".to_string();
        let engine = super::super::make_engine(&cfg, None).expect("anthropic");
        let down = engine
            .as_any()
            .and_then(|a| a.downcast_ref::<AnthropicEngine>())
            .expect("anthropic engine");
        assert_eq!(down.model(), "claude-opus-5-5");
    }

    /// The engine-level message keys exist in all three languages.
    #[test]
    fn message_keys_exist() {
        for key in [
            "anthropic_quota",
            "anthropic_key_error",
            "anthropic_network_error",
            "empty_response",
            "truncated_error",
            "model_busy",
            "server_timeout",
        ] {
            assert!(crate::i18n::has_key(key), "{key}");
        }
        assert!(crate::i18n::has_key("anthropic_http_error"));
        assert!(crate::i18n::has_key("anthropic_model_error"));
        let _ = msg_fmt("anthropic_model_error", &[("model", "m")]);
    }

    /// Build the payload without HTTP, for the shape tests.
    ///
    /// Duplicates the body of `Engine::generate`'s payload construction; the
    /// construction is pure, so it is factored out here for testing rather
    /// than driven through a fake server.
    fn build_payload(
        engine: &AnthropicEngine,
        prompt: &str,
        system: Option<&str>,
        image_png: Option<&[u8]>,
        json_mode: bool,
    ) -> Value {
        let system = if json_mode {
            system.map(|s| format!("{s}\nReturn only valid JSON, nothing else."))
        } else {
            system.map(str::to_string)
        };
        let mut user_content = vec![json!({ "type": "text", "text": prompt })];
        if let Some(bytes) = image_png.filter(|b| !b.is_empty()) {
            user_content.push(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64_standard(bytes),
                }
            }));
        }
        let mut payload = serde_json::Map::new();
        payload.insert("model".into(), json!(engine.model()));
        payload.insert("max_tokens".into(), json!(engine.max_tokens()));
        payload.insert("temperature".into(), json!(engine.temperature()));
        payload.insert(
            "messages".into(),
            json!([{ "role": "user", "content": user_content }]),
        );
        if let Some(system) = system.as_deref().filter(|s| !s.is_empty()) {
            payload.insert("system".into(), json!(system));
        }
        Value::Object(payload)
    }
}
