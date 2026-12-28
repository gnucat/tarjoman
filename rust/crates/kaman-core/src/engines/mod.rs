//! The three translation engines and the factory that builds one.
//!
//! Ports `kaman_core.py` L2763–3895: `_url_opener`, [`BaseEngine`],
//! `_is_connection_refused`, `_is_loopback_url`, [`GeminiEngine`],
//! [`OpenAICompatEngine`], [`AnthropicEngine`], `estimate_anthropic_cost`,
//! `estimate_anthropic_cost_for_pages` and `make_engine`.
//!
//! ## Inheritance becomes composition
//!
//! Python's engines share behaviour through `BaseEngine`: a request counter,
//! an `on_request` callback, a `should_continue` cancel callback, a
//! `test_mode` flag that collapses retries to one attempt, and four helpers
//! (`_max_attempts`, `_note_request`, `_check_cancel`, `_sleep_cancellable`,
//! `_run_cancellable`). Rust has no such inheritance, so the shared state and
//! helpers live in [`EngineBase`], which each engine owns as a field, and the
//! common behaviour is exposed through the object-safe [`Engine`] trait.
//!
//! The trait is deliberately small — `provider`, `generate`, `test` are
//! required, everything else is a provided method delegating to the engine's
//! [`EngineBase`] — so a `Box<dyn Engine>` can be handed to `translate_page`
//! (M2) and to the GUI worker without knowing which provider it holds.
//!
//! ## `google-genai` becomes plain REST
//!
//! Python drove Gemini through the `google-genai` SDK and the other two
//! engines through `urllib`. [`gemini::GeminiEngine`] here speaks the REST
//! endpoint directly (`POST {base}/v1beta/models/{model}:generateContent`,
//! `:streamGenerateContent` when streaming) so all three engines share one
//! HTTP shape, one retry policy and one test harness. The SDK's error object
//! (`APIError.code`) is replaced by the HTTP status plus the response body,
//! which is what the status/error mapping actually read.
//!
//! ## The tunnel is gone
//!
//! Four `tunnel` call sites lived in this slice (`_url_opener`'s
//! `secure_ssl_context`, `GeminiEngine.__init__`'s TLS-1.2 verify and the
//! config/tunnel plumbing). The Aether/Psiphon subsystem is out of scope, so
//! they are dropped: `reqwest` honours the system and `HTTPS_PROXY` proxies
//! itself. The `proxy_url` *parameter* stays — an explicit proxy from the
//! caller still overrides the environment — and the loopback guard
//! ([`is_loopback_url`] + [`EngineBase::build_client`]) is ported, because it
//! is about `trust_env`, not about the tunnel.
//!
//! ## Approximations worth knowing
//!
//! - **Cancel abandons the request.** Python ran the blocking request in a
//!   daemon thread and returned `CancelledError` immediately, letting the
//!   request finish (or not) in the background. [`EngineBase::run_cancellable`]
//!   does the same with a real thread plus a channel: the caller gets
//!   `Error::Cancelled` at once and the detached worker keeps going.
//! - **The soft deadline is a 504.** `_run_cancellable(fn, deadline_s=25)`
//!   raised `TimeoutError`; Gemini read that as "busy" and moved to the next
//!   fallback model. Here it returns `Error::Transient { code: Some(504) }`,
//!   which is exactly what `_call` raised when there was no next model.
//! - **Socket timeouts are request timeouts.** `urllib`'s `timeout` argument
//!   is a per-read socket timeout; `reqwest`'s is the whole request. The
//!   numbers are carried over unchanged, so a slow server is cut off at the
//!   same wall-clock point either way, but a *streaming* reply is now bounded
//!   by [`OpenAICompatEngine`] `STREAM_TOTAL_CAP_SEC` rather than by the
//!   per-read timeout.
//! - **`ensure_indicator_assets` is drawn by hand**, not by Pillow: the four
//!   icon PNGs are rasterised with the `image` crate. See
//!   [`ensure_indicator_assets`].

pub mod anthropic;
pub mod cost;
pub mod gemini;
pub mod openai_compat;

use std::any::Any;
use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::config::Provider;
use crate::error::{Error, Result};
use crate::i18n::{msg, msg_fmt};
use crate::page::TextLayerHealth;
use crate::types::{PageRoute, QualityMode};

pub use anthropic::AnthropicEngine;
pub use cost::{estimate_anthropic_cost, estimate_anthropic_cost_for_pages, CostEstimate};
pub use gemini::GeminiEngine;
pub use openai_compat::OpenAiCompatEngine;

/// Seconds of inactivity before a sleep slice is interrupted, matching
/// Python's `time.sleep(min(0.1, remaining))` poll interval.
pub const CANCEL_POLL: Duration = Duration::from_millis(100);

/// How many HTTP attempts a normal run makes, and how many the connection
/// test makes. Python: `_max_attempts()` → `1 if test_mode else 4`.
pub const MAX_ATTEMPTS: usize = 4;
pub const TEST_ATTEMPTS: usize = 1;

/// Initial backoff between attempts, in seconds. Python: `delay = 5`.
pub const RETRY_DELAY_SEC: u64 = 5;

/// How the caller is told about each real request, and whether to keep going.
///
/// Both are `Box<dyn FnMut…>` rather than `&dyn` because the engine outlives
/// the closure's owner (the GUI holds an `Engine` while the worker thread
/// runs) and because they are mutated from inside the engine.
pub type OnRequest = Box<dyn FnMut(usize) + Send>;
pub type ShouldContinue = Box<dyn FnMut() -> bool + Send>;

/// `engine.last_run_stats` — per-page run statistics.
///
/// Python built this dict inside `translate_page` (M2) and handed it to the
/// engine; the engine only ever *read* `request_count` off the base to
/// subtract its own baseline. The struct exists here so M2 and the GUI have
/// one shape to agree on.
#[derive(Debug, Clone, PartialEq)]
pub struct RunStats {
    /// Requests this page made, excluding the engine's baseline.
    pub requests: usize,
    /// The configured quality mode.
    pub mode: QualityMode,
    /// The route the page took.
    pub route: PageRoute,
    /// `None` until the text layer has been assessed.
    pub health: Option<TextLayerHealth>,
    /// Defects found before the review pass.
    pub issues_before: Vec<String>,
    /// Defects found after it.
    pub issues_after: Vec<String>,
}

impl Default for RunStats {
    /// Python had no default here (`last_run_stats` simply started as `None`);
    /// this only backs [`EngineBase::last_run_stats_mut`], whose route has not
    /// been decided yet. [`PageRoute::Empty`] is the "not routed" sentinel —
    /// nothing in the pipeline treats it as a real outcome until a page has
    /// been assessed.
    fn default() -> Self {
        RunStats {
            requests: 0,
            mode: QualityMode::default(),
            route: PageRoute::Empty,
            health: None,
            issues_before: Vec::new(),
            issues_after: Vec::new(),
        }
    }
}

/// The state and helpers `BaseEngine` gave all three engines by inheritance.
///
/// Every engine owns one. The [`Engine`] trait's provided methods delegate to
/// it, so a `Box<dyn Engine>` caller never needs to know which engine it has.
pub struct EngineBase {
    provider: Provider,
    request_count: usize,
    on_request: Option<OnRequest>,
    should_continue: Option<ShouldContinue>,
    test_mode: bool,
    last_used_model: String,
    fallback_notice: String,
    last_run_stats: Option<RunStats>,
    /// Guards `request_count` — Python's `_REQUEST_COUNT_LOCK`. Only needed
    /// because several engines can be driven from the GUI's worker threads at
    /// once; the counter itself is per engine.
    count_lock: Mutex<()>,
}

impl fmt::Debug for EngineBase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineBase")
            .field("provider", &self.provider)
            .field("request_count", &self.request_count)
            .field("test_mode", &self.test_mode)
            .field("last_used_model", &self.last_used_model)
            .field("fallback_notice", &self.fallback_notice)
            .finish_non_exhaustive()
    }
}

impl EngineBase {
    /// A fresh base for `provider`. Nothing is wired: `on_request` and
    /// `should_continue` are set by the caller (the page pipeline sets both).
    pub fn new(provider: Provider) -> Self {
        EngineBase {
            provider,
            request_count: 0,
            on_request: None,
            should_continue: None,
            test_mode: false,
            last_used_model: String::new(),
            fallback_notice: String::new(),
            last_run_stats: None,
            count_lock: Mutex::new(()),
        }
    }

    pub fn provider(&self) -> Provider {
        self.provider
    }

    /// `_max_attempts()` — one attempt in connection-test mode, four otherwise.
    pub fn max_attempts(&self) -> usize {
        if self.test_mode {
            TEST_ATTEMPTS
        } else {
            MAX_ATTEMPTS
        }
    }

    /// `_note_request()`: count one real HTTP attempt and tell the caller.
    pub fn note_request(&mut self) {
        let count = {
            // Poisoning only means another thread panicked mid-count; the
            // count itself is still consistent.
            let _guard = self.count_lock.lock();
            self.request_count += 1;
            self.request_count
        };
        if let Some(callback) = self.on_request.as_mut() {
            callback(count);
        }
    }

    pub fn request_count(&self) -> usize {
        self.request_count
    }

    /// `_check_cancel()`: `Err(Cancelled)` when the caller said stop.
    pub fn check_cancel(&mut self) -> Result<()> {
        // The callback is called outside the match so the pattern guard does
        // not have to borrow it twice.
        let stopped = match self.should_continue.as_mut() {
            Some(callback) => !callback(),
            None => false,
        };
        if stopped {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }

    /// `_sleep_cancellable(seconds)`: a sleep that wakes the instant the
    /// caller cancels, instead of holding the UI for up to 20s.
    pub fn sleep_cancellable(&mut self, seconds: u64) -> Result<()> {
        let end_at = Instant::now() + Duration::from_secs(seconds);
        loop {
            self.check_cancel()?;
            let remaining = end_at.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(());
            }
            std::thread::sleep(remaining.min(CANCEL_POLL));
        }
    }

    /// `_run_cancellable(fn, deadline_s)`: run a blocking request off the
    /// caller's thread so cancel returns immediately.
    ///
    /// The closure is `Send + 'static` and runs on its own thread; the caller
    /// polls for the result while checking `should_continue` every
    /// [`CANCEL_POLL`]. On cancel the worker is *abandoned* (it keeps running
    /// to completion, exactly like Python's daemon thread) and `Cancelled`
    /// comes back — no new attempt starts, so no quota is burned.
    ///
    /// `deadline` is the connection test's soft cap: when it passes the
    /// request is treated as busy and `Error::Transient { code: Some(504) }`
    /// is returned, which is what Python's `TimeoutError` became one frame
    /// later in `GeminiEngine._call`.
    ///
    /// With no cancel callback and no deadline the closure runs inline, which
    /// is the fast path Python took and what the unit tests exercise.
    pub fn run_cancellable<T, F>(&mut self, deadline: Option<Duration>, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        self.check_cancel()?;
        if self.should_continue.is_none() && deadline.is_none() {
            return f();
        }

        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(f());
        });

        let deadline_at = deadline.map(|seconds| Instant::now() + seconds);
        loop {
            match receiver.recv_timeout(CANCEL_POLL) {
                Ok(result) => return result,
                // The sender always sends exactly once, so a disconnect can
                // only mean the worker panicked — treat it as a failure
                // rather than spinning.
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(Error::msg(msg("engine_error")));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }
            self.check_cancel()?;
            if let Some(at) = deadline_at {
                if Instant::now() >= at {
                    return Err(Error::Transient {
                        message: msg("model_busy"),
                        code: Some(504),
                    });
                }
            }
        }
    }

    // -- connection state --------------------------------------------------

    pub fn set_test_mode(&mut self, test_mode: bool) {
        self.test_mode = test_mode;
    }

    pub fn test_mode(&self) -> bool {
        self.test_mode
    }

    pub fn set_on_request(&mut self, callback: OnRequest) {
        self.on_request = Some(callback);
    }

    pub fn set_should_continue(&mut self, callback: ShouldContinue) {
        self.should_continue = Some(callback);
    }

    pub fn last_used_model(&self) -> &str {
        &self.last_used_model
    }

    pub fn set_last_used_model(&mut self, model: &str) {
        self.last_used_model = model.to_string();
    }

    /// 3.5.0: a fallback model is never silent — the notice is filled in when
    /// one answers, and the UI shows it right there.
    pub fn fallback_notice(&self) -> &str {
        &self.fallback_notice
    }

    /// Read the fallback notice once and clear it, through
    /// [`crate::verify::pop_fallback_notice`], so the UI cannot show the same
    /// "used a fallback model" line twice.
    pub fn pop_fallback_notice(&mut self) -> String {
        let mut take = || std::mem::take(&mut self.fallback_notice);
        crate::verify::pop_fallback_notice(&mut take)
    }

    pub fn last_run_stats(&self) -> Option<&RunStats> {
        self.last_run_stats.as_ref()
    }

    pub fn set_last_run_stats(&mut self, stats: RunStats) {
        self.last_run_stats = Some(stats);
    }

    pub fn last_run_stats_mut(&mut self) -> &mut RunStats {
        self.last_run_stats.get_or_insert_with(RunStats::default);
        // `get_or_insert_with` returns the borrow; safe because the
        // insert above guarantees `Some`.
        self.last_run_stats.as_mut().expect("just inserted")
    }

    /// [`build_client`] for this engine's proxy and base URL.
    pub fn build_client(
        &self,
        proxy_url: &str,
        base_url: &str,
    ) -> Result<reqwest::blocking::Client> {
        build_client(proxy_url, base_url)
    }

    /// The base URL with trailing `/` removed, as every Python engine did.
    pub fn strip_trailing_slashes(url: &str) -> String {
        url.trim().trim_end_matches('/').to_string()
    }
}

/// Build the shared [`reqwest::blocking::Client`] an engine holds.
///
/// Each engine builds **one** client in its constructor and reuses it for the
/// book (Python's `_url_opener` / `genai.Client` were per-engine too), because
/// the client owns the connection pool and rebuilding it would re-handshake on
/// every page.
///
/// - `proxy_url` non-empty → that proxy for every scheme, overriding the
///   environment (Python's `ProxyHandler({"http": proxy, "https": proxy})`).
/// - otherwise the environment/OS proxy is honoured, and a **loopback**
///   base URL disables it: a local VPN or system proxy refuses loopback
///   targets with a 503 and the gateway is never contacted
///   (`trust_env=False`).
pub fn build_client(proxy_url: &str, base_url: &str) -> Result<reqwest::blocking::Client> {
    let mut builder = reqwest::blocking::Client::builder().user_agent(format!(
        "kaman-ai-translator/{}",
        crate::config::APP_VERSION
    ));
    let proxy = proxy_url.trim();
    if !proxy.is_empty() {
        let parsed =
            reqwest::Proxy::all(proxy).map_err(|_| Error::msg(msg("gemini_proxy_invalid")))?;
        builder = builder.proxy(parsed);
    } else if is_loopback_url(base_url) {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| Error::msg(format!("http client: {e}")))
}

/// The contract every engine implements.
///
/// Object-safe on purpose: `make_engine` hands back a
/// `Box<dyn Engine>`, and `translate_page` (M2) plus the GUI worker drive it
/// without naming the provider.
pub trait Engine: Send + fmt::Debug {
    /// Borrow the shared bookkeeping (request count, cancel, notices).
    fn base(&self) -> &EngineBase;

    /// Mutably borrow it — `set_test_mode`, `set_should_continue` and friends.
    fn base_mut(&mut self) -> &mut EngineBase;

    /// Which provider this engine is.
    fn provider(&self) -> Provider;

    /// Translate `prompt`.
    ///
    /// `system` is the effective direction prompt (already carrying the
    /// quality block and the target-language line — see
    /// [`crate::directions`], which folds them in). `image_png` is a rendered
    /// page for the vision routes. `json_mode` asks for structured output.
    ///
    /// `on_delta` receives the **accumulated** reply so far, not one
    /// incremental piece: Python's `_post_stream` called
    /// `on_delta("".join(parts))`, throttled to ~0.8s, so a live view can be
    /// re-rendered from the snapshot alone.
    fn generate(
        &mut self,
        prompt: &str,
        system: Option<&str>,
        image_png: Option<&[u8]>,
        json_mode: bool,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<String>;

    /// The connection test: one short request, one attempt, no retry.
    ///
    /// Returns `(ok, message)`. [`Error::Cancelled`] propagates rather than
    /// becoming `false`, because "the user pressed stop" is not a failed
    /// connection.
    fn test(&mut self) -> Result<(bool, String)> {
        let result = self.generate(
            "Reply with the single word: OK",
            Some("You answer with one word."),
            None,
            false,
            None,
        );
        match result {
            Ok(out) => {
                let reply = out.trim();
                let reply = if reply.is_empty() {
                    match crate::i18n::get_language() {
                        crate::types::Lang::Ar => "(فارغ)",
                        crate::types::Lang::En => "(empty)",
                        crate::types::Lang::Fa => "(خالی)",
                    }
                    .to_string()
                } else {
                    reply.chars().take(60).collect()
                };
                Ok((true, msg_fmt("test_ok", &[("reply", &reply)])))
            }
            Err(Error::Cancelled) => Err(Error::Cancelled),
            Err(other) => Ok((false, msg_fmt("test_fail", &[("detail", other.message())]))),
        }
    }

    /// `BaseEngine.provider` as a display string, for logs and the GUI.
    fn provider_name(&self) -> &'static str {
        self.provider().as_str()
    }

    /// Downcast a `Box<dyn Engine>` to the concrete engine.
    ///
    /// The page pipeline never needs this — it only calls `generate` — but the
    /// connection-test dialog and the settings dialog do (to show which model
    /// answered, or to read the profile back), and Rust's alternative to
    /// Python's `isinstance` is a downcast.
    fn as_any(&self) -> Option<&dyn Any>;

    /// [`Engine::as_any`] for `&mut self`.
    fn as_any_mut(&mut self) -> Option<&mut dyn Any>;
}

/// `Box<dyn Engine>` and `&mut dyn Engine` are themselves engines.
///
/// [`make_engine`] hands back a `Box<dyn Engine>` and [`crate::translate::translate_page`]
/// takes `E: Engine`, so without this the GUI worker could not pass the box it
/// was given: the trait is object-safe (so the box can be *made*) but nothing
/// said the box could be *used* as an engine. Both impls forward every method,
/// which is why the `?Sized` bound is on the target and not on the wrapper.
impl<E: Engine + ?Sized> Engine for Box<E> {
    fn base(&self) -> &EngineBase {
        E::base(self)
    }

    fn base_mut(&mut self) -> &mut EngineBase {
        E::base_mut(self)
    }

    fn provider(&self) -> Provider {
        E::provider(self)
    }

    fn generate(
        &mut self,
        prompt: &str,
        system: Option<&str>,
        image_png: Option<&[u8]>,
        json_mode: bool,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<String> {
        E::generate(self, prompt, system, image_png, json_mode, on_delta)
    }

    fn as_any(&self) -> Option<&dyn Any> {
        E::as_any(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        E::as_any_mut(self)
    }
}

impl<E: Engine + ?Sized> Engine for &mut E {
    fn base(&self) -> &EngineBase {
        (**self).base()
    }

    fn base_mut(&mut self) -> &mut EngineBase {
        (**self).base_mut()
    }

    fn provider(&self) -> Provider {
        (**self).provider()
    }

    fn generate(
        &mut self,
        prompt: &str,
        system: Option<&str>,
        image_png: Option<&[u8]>,
        json_mode: bool,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<String> {
        (**self).generate(prompt, system, image_png, json_mode, on_delta)
    }

    fn as_any(&self) -> Option<&dyn Any> {
        (**self).as_any()
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        (**self).as_any_mut()
    }
}

/// Python's `_is_connection_refused`: the destination refused the connection
/// outright (a local server that is not running). Retrying returns the same
/// answer more slowly — the connection test to a stopped 9Router took 46s
/// (4 attempts × refused + backoff) — so this is a *final* error.
///
/// `reqwest` buries the `io::Error` inside its own error chain, so the walk
/// replaces Python's `getattr(reason, "errno") in (111, 10061)` /
/// `winerror == 10061` probe.
pub fn is_connection_refused(err: &reqwest::Error) -> bool {
    // `source()` comes from the `std::error::Error` impl, so the trait has to
    // be in scope.
    use std::error::Error as _;
    let mut source = err.source();
    while let Some(current) = source {
        if let Some(io_err) = current.downcast_ref::<std::io::Error>() {
            if io_err.kind() == std::io::ErrorKind::ConnectionRefused {
                return true;
            }
            if matches!(io_err.raw_os_error(), Some(111) | Some(10061)) {
                return true;
            }
        }
        source = current.source();
    }
    false
}

/// Python's `_is_loopback_url`: the address is on this machine, so it must be
/// reached directly rather than through the OS-wide proxy.
///
/// `localhost` / `127.0.0.1` / `::1` / `0.0.0.0`. A parse failure is simply
/// "not loopback" — the request then follows the environment proxy, which is
/// what Python's `urlparse(...).hostname or ""` produced.
pub fn is_loopback_url(url: &str) -> bool {
    let host = match url::host(url) {
        Some(host) => host,
        None => return false,
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1" | "[::1]" | "0.0.0.0"
    )
}

mod url {
    /// The lowercased host of `url`, without the port or brackets.
    ///
    /// `urllib.parse.urlparse(url).hostname` lowercases and strips the port;
    /// a full URL parse would need `reqwest::Url`, which rejects a bare
    /// `localhost:11434/v1` (no scheme) that users do paste into the profile.
    /// So the scheme is split off by hand and the `authority` section is
    /// read directly — same answers, more forgiving input.
    pub fn host(url: &str) -> Option<String> {
        let rest = url.trim();
        let (_, rest) = match rest.find("://") {
            Some(index) => (&rest[..index], &rest[index + 3..]),
            None => ("", rest),
        };
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        let authority = authority.rsplit('@').next().unwrap_or(authority);
        // Python's `urlparse().hostname` lowercases and strips the port and
        // the brackets off an IPv6 literal, so `[::1]:9` yields `::1`. Python
        // keeps `"[::1]"` in its loopback tuple as well, which is then dead
        // weight; the bracketed spelling is still accepted in
        // [`super::is_loopback_url`].
        let host = match authority.rfind(':') {
            // Only strip the port when what follows is a number, so an
            // unbracketed IPv6 host is not mangled. `rfind` (not `find`) is
            // what makes a *bracketed* IPv6 host work: the port separator is
            // the last colon, and the digits before it are inside the
            // brackets.
            Some(index)
                if !authority[index + 1..].is_empty()
                    && authority[index + 1..].chars().all(|c| c.is_ascii_digit()) =>
            {
                &authority[..index]
            }
            _ => authority,
        };
        let host = host.trim_matches(|c| c == '[' || c == ']');
        if host.is_empty() {
            return None;
        }
        Some(host.to_string())
    }

    /// The port of `url`, or `None` when it has none (or a non-numeric one).
    ///
    /// `urllib.parse.urlparse(url).port` raises `ValueError` on an
    /// out-of-range port; here that is simply `None`, and callers fall back to
    /// the scheme default.
    pub fn port(url: &str) -> Option<u16> {
        let rest = url.trim();
        let (_, rest) = match rest.find("://") {
            Some(index) => (&rest[..index], &rest[index + 3..]),
            None => ("", rest),
        };
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        let authority = authority.rsplit('@').next().unwrap_or(authority);
        let index = authority.rfind(':')?;
        let digits = &authority[index + 1..];
        if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        digits.parse().ok()
    }
}

/// The four icon PNGs (`check` / `radio` / `up` / `down`) the settings dialog
/// and the batch dialog draw instead of a font glyph.
///
/// Python used Pillow to rasterise them into `config_dir()/assets` on first
/// use. The `image` crate is already a dependency, so the same four images are
/// drawn here — same geometry, same colours, no new dependency.
///
/// Returns the paths (forward-slash separated, as Python's
/// `p.replace("\\", "/")` did), or `(None, None, None, None)` when the assets
/// folder cannot be created — Python's `except OSError: return None × 4`.
pub fn ensure_indicator_assets() -> (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
) {
    let assets = crate::config::config_dir().join("assets");
    if std::fs::create_dir_all(&assets).is_err() {
        return (None, None, None, None);
    }

    const CHECK: [u8; 4] = [37, 99, 235, 255];
    const WHITE: [u8; 4] = [255, 255, 255, 255];
    const ARROW: [u8; 4] = [248, 250, 252, 255];

    let check_path = assets.join("check.png");
    let radio_path = assets.join("radio.png");
    let up_path = assets.join("up.png");
    let down_path = assets.join("down.png");

    if !check_path.exists() {
        // A rounded square (radius 7) with a 5px check mark through it.
        let mut img = image::RgbaImage::new(32, 32);
        fill_rounded_rect(&mut img, 2, 2, 30, 30, 7, CHECK);
        draw_polyline(&mut img, &[(9, 17), (14, 23), (24, 9)], 5, WHITE);
        let _ = save_png(&img, &check_path);
    }
    if !radio_path.exists() {
        // Three concentric circles: ring, white ring, dot.
        let mut img = image::RgbaImage::new(32, 32);
        fill_disc(&mut img, 16, 16, 14.0, CHECK);
        fill_disc(&mut img, 16, 16, 6.5, WHITE);
        fill_disc(&mut img, 16, 16, 2.5, CHECK);
        let _ = save_png(&img, &radio_path);
    }
    if !up_path.exists() {
        let mut img = image::RgbaImage::new(16, 14);
        fill_triangle(&mut img, [(8, 3), (3, 11), (13, 11)], ARROW);
        let _ = save_png(&img, &up_path);
    }
    if !down_path.exists() {
        let mut img = image::RgbaImage::new(16, 14);
        fill_triangle(&mut img, [(8, 11), (3, 3), (13, 3)], ARROW);
        let _ = save_png(&img, &down_path);
    }

    /// Python returned `p.replace("\\", "/")` for each path, so the GUI can
    /// show them without escaping.
    fn asset_path(path: &std::path::Path) -> Option<String> {
        let rendered = path.to_string_lossy().replace('\\', "/");
        (!rendered.is_empty()).then_some(rendered)
    }

    (
        asset_path(&check_path),
        asset_path(&radio_path),
        asset_path(&up_path),
        asset_path(&down_path),
    )
}

fn save_png(img: &image::RgbaImage, path: &std::path::Path) -> image::ImageResult<()> {
    use std::io::Write as _;
    let mut writer = std::io::BufWriter::new(std::fs::File::create(path)?);
    image::DynamicImage::ImageRgba8(img.clone()).save(&mut writer, image::ImageFormat::PNG)?;
    writer.flush()?;
    Ok(())
}

/// Pillow's `draw.rounded_rectangle([2, 2, 29, 29], radius=7, fill=…)`.
fn fill_rounded_rect(
    img: &mut image::RgbaImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    r: u32,
    color: [u8; 4],
) {
    for y in y0..y1 {
        for x in x0..x1 {
            let inside = if x < x0 + r && y < y0 + r {
                // Top-left corner arc.
                let (dx, dy) = (x0 + r - x, y0 + r - y);
                f64::from(dx * dx + dy * dy) <= f64::from(r * r)
            } else if x >= x1 - r && y < y0 + r {
                let (dx, dy) = (x - (x1 - r - 1), y0 + r - y);
                f64::from(dx * dx + dy * dy) <= f64::from(r * r)
            } else if x < x0 + r && y >= y1 - r {
                let (dx, dy) = (x0 + r - x, y - (y1 - r - 1));
                f64::from(dx * dx + dy * dy) <= f64::from(r * r)
            } else if x >= x1 - r && y >= y1 - r {
                let (dx, dy) = (x - (x1 - r - 1), y - (y1 - r - 1));
                f64::from(dx * dx + dy * dy) <= f64::from(r * r)
            } else {
                true
            };
            if inside {
                img.put_pixel(x, y, image::Rgba(color));
            }
        }
    }
}

/// Pillow's `draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=…)`.
fn fill_disc(img: &mut image::RgbaImage, cx: u32, cy: u32, radius: f64, color: [u8; 4]) {
    let limit = (radius.ceil() as u32) + 1;
    for dy in 0..=limit {
        for dx in 0..=limit {
            let dist = f64::from(dx * dx + dy * dy);
            if dist > radius * radius {
                continue;
            }
            for (x, y) in [
                (cx.wrapping_sub(dx), cy.wrapping_sub(dy)),
                (cx + dx, cy.wrapping_sub(dy)),
                (cx.wrapping_sub(dx), cy + dy),
                (cx + dx, cy + dy),
            ] {
                if x < img.width() && y < img.height() {
                    img.put_pixel(x, y, image::Rgba(color));
                }
            }
        }
    }
}

/// Pillow's `draw.polygon(points, fill=…)`, filled by scanline.
fn fill_triangle(img: &mut image::RgbaImage, points: [(u32, u32); 3], color: [u8; 4]) {
    let ys: Vec<u32> = points.iter().map(|(_, y)| *y).collect();
    let min_y = ys.iter().min().copied().unwrap_or(0);
    let max_y = ys.iter().max().copied().unwrap_or(0);
    for y in min_y..=max_y {
        let mut xs: Vec<f64> = Vec::new();
        for edge in 0..3 {
            let (ax, ay) = points[edge];
            let (bx, by) = points[(edge + 1) % 3];
            if (ay <= y && by > y) || (by <= y && ay > y) {
                // The vertices are `u32`, but the scanline `y` can sit below
                // `ay` (a horizontal edge at `max_y` satisfies the guard), so
                // the differences are signed.
                let (y, ay, by) = (y as f64, ay as f64, by as f64);
                let t = (y - ay) / (by - ay);
                xs.push(f64::from(ax) + t * (f64::from(bx) - f64::from(ax)));
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for pair in xs.windows(2) {
            let (from, to) = (pair[0].ceil() as u32, pair[1].floor() as u32);
            for x in from..=to.min(img.width() - 1) {
                img.put_pixel(x, y, image::Rgba(color));
            }
        }
    }
}

/// A 5px-wide stroke through the given points, with round joins — Pillow's
/// `draw.line(points, fill=…, width=5, joint="curve")`.
fn draw_polyline(img: &mut image::RgbaImage, points: &[(u32, u32)], width: u32, color: [u8; 4]) {
    let half = (width / 2) as f64;
    for segment in points.windows(2) {
        let (ax, ay) = (segment[0].0 as f64, segment[0].1 as f64);
        let (bx, by) = (segment[1].0 as f64, segment[1].1 as f64);
        let steps = (bx - ax).abs().max((by - ay).abs()) as u32 * 4 + 1;
        for step in 0..=steps {
            let t = f64::from(step) / f64::from(steps);
            let x = ax + t * (bx - ax);
            let y = ay + t * (by - ay);
            let (xi, yi) = (x as u32, y as u32);
            for dy in 0..=(width as u32) {
                for dx in 0..=(width as u32) {
                    let dist = f64::from(dx * dx + dy * dy).sqrt() - half;
                    if dist > 0.5 {
                        continue;
                    }
                    for (px, py) in [
                        (xi.wrapping_sub(dx / 2), yi.wrapping_sub(dy / 2)),
                        (xi + dx / 2, yi.wrapping_sub(dy / 2)),
                        (xi.wrapping_sub(dx / 2), yi + dy / 2),
                        (xi + dx / 2, yi + dy / 2),
                    ] {
                        if px < img.width() && py < img.height() {
                            img.put_pixel(px, py, image::Rgba(color));
                        }
                    }
                }
            }
        }
    }
}

/// Real `reqwest::Error`s for the transport-mapping tests.
///
/// `reqwest::Error` has no public constructor, so a timeout or a refused
/// connection can only come from an actual request.
#[cfg(test)]
pub(crate) mod probe {
    use super::Duration;

    /// A port nobody listens on: the OS answers RST straight away.
    pub fn refused() -> reqwest::Error {
        let port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            listener.local_addr().expect("addr").port()
        };
        let client = reqwest::blocking::Client::builder()
            .no_proxy()
            .build()
            .expect("client");
        let error = client
            .get(format!("http://127.0.0.1:{port}/"))
            .send()
            .expect_err("nothing listens on that port");
        assert!(super::is_connection_refused(&error));
        error
    }

    /// A listener that accepts and then says nothing, cut off by the client's
    /// own timeout.
    pub fn timeout() -> reqwest::Error {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(250))
            .build()
            .expect("client");
        let error = client
            .get(format!("http://{addr}/"))
            .send()
            .expect_err("the listener never answers");
        assert!(error.is_timeout());
        error
    }
}

/// Build the engine `cfg.provider` names — Python's `make_engine(cfg,
/// proxy_url=None)`.
///
/// `proxy_url` overrides every engine's proxy; `None` keeps the historical
/// behaviour (only Gemini reads `gemini_proxy`, the others go direct).
///
/// The Anthropic branch also decides the *model*: a config that still carries
/// the Gemini default is not a Claude model ID, so [`config::ANTHROPIC_DEFAULT_MODEL`]
/// is substituted. `anthropic_base_mode == "custom"` lets a gateway through,
/// but the OpenAI loopback default is never allowed to become the Anthropic
/// endpoint.
pub fn make_engine(
    cfg: &crate::config::Config,
    proxy_url: Option<&str>,
) -> Result<Box<dyn Engine>> {
    match cfg.provider {
        Provider::OpenAi => {
            let proxy = proxy_url.unwrap_or("").trim().to_string();
            let engine = OpenAiCompatEngine::new(
                &cfg.base_url,
                &cfg.api_key,
                &cfg.model,
                cfg.temperature,
                &proxy,
            )?;
            Ok(Box::new(engine))
        }
        Provider::Anthropic => {
            let key = cfg.api_key.trim();
            if key.is_empty() {
                return Err(Error::msg(msg("anthropic_key_missing")));
            }
            let mut model = cfg.model.trim().to_string();
            if model.is_empty() || model == crate::config::GEMINI_DEFAULT_MODEL {
                model = crate::config::ANTHROPIC_DEFAULT_MODEL.to_string();
            }
            let base_url = if cfg.anthropic_base_mode == "default" {
                crate::config::ANTHROPIC_API_BASE_URL.to_string()
            } else {
                let stored = cfg.base_url.trim().to_string();
                if EngineBase::strip_trailing_slashes(&stored)
                    == crate::config::OPENAI_LOOPBACK_BASE_URL
                {
                    String::new()
                } else {
                    stored
                }
            };
            let proxy = proxy_url.unwrap_or("").trim().to_string();
            // `make_engine` never overrides `max_tokens` in Python either — it
            // relies on the constructor's default.
            let engine = AnthropicEngine::new(
                key,
                &model,
                cfg.temperature,
                crate::config::ANTHROPIC_DEFAULT_MAX_TOKENS,
                &base_url,
                &proxy,
            )?;
            Ok(Box::new(engine))
        }
        Provider::Gemini => {
            let key = cfg.api_key.trim();
            if key.is_empty() {
                return Err(Error::msg(msg("gemini_key_missing")));
            }
            let endpoint = cfg.base_url.trim().to_string();
            let endpoint = if EngineBase::strip_trailing_slashes(&endpoint)
                == crate::config::OPENAI_LOOPBACK_BASE_URL
            {
                String::new()
            } else {
                endpoint
            };
            let proxy = proxy_url
                .map(str::to_string)
                .unwrap_or_else(|| cfg.gemini_proxy.trim().to_string());
            let engine = GeminiEngine::new(
                key,
                &cfg.model,
                cfg.temperature,
                &endpoint,
                &proxy,
                cfg.gemini_fallback,
            )?;
            Ok(Box::new(engine))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::probe;

    /// `Engine::as_any` returns `Option<&dyn Any>`, so a downcast is two
    /// `Option`/`Result` layers. These three keep the factory tests readable.
    fn downcast_anthropic(engine: &Box<dyn Engine>) -> &AnthropicEngine {
        engine
            .as_any()
            .and_then(|a| a.downcast_ref::<AnthropicEngine>())
            .expect("anthropic engine")
    }

    fn downcast_gemini(engine: &Box<dyn Engine>) -> &GeminiEngine {
        engine
            .as_any()
            .and_then(|a| a.downcast_ref::<GeminiEngine>())
            .expect("gemini engine")
    }

    fn downcast_openai(engine: &Box<dyn Engine>) -> &OpenAiCompatEngine {
        engine
            .as_any()
            .and_then(|a| a.downcast_ref::<OpenAiCompatEngine>())
            .expect("openai engine")
    }

    /// A scripted engine: returns canned replies and records every call. It
    /// stands in for the GUI's worker in the cancel and request-count tests,
    /// exactly like Python's `BoomEngine` / `SlowEngine` fakes.
    #[derive(Debug)]
    struct Scripted {
        base: EngineBase,
        replies: Vec<String>,
        calls: Vec<String>,
        /// How long each call blocks, so a cancel test can prove the request
        /// is abandoned rather than waited for.
        block: Duration,
    }

    impl Scripted {
        fn new(replies: &[&str], block: Duration) -> Self {
            Scripted {
                base: EngineBase::new(Provider::Gemini),
                replies: replies.iter().map(|s| s.to_string()).collect(),
                calls: Vec::new(),
                block,
            }
        }

        /// The prompts this engine was asked for, in order.
        fn calls(&self) -> &[String] {
            &self.calls
        }
    }

    impl Engine for Scripted {
        fn base(&self) -> &EngineBase {
            &self.base
        }
        fn base_mut(&mut self) -> &mut EngineBase {
            &mut self.base
        }
        fn provider(&self) -> Provider {
            self.base.provider()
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
            _system: Option<&str>,
            _image_png: Option<&[u8]>,
            _json_mode: bool,
            _on_delta: Option<&mut dyn FnMut(&str)>,
        ) -> Result<String> {
            // The real engines check cancel inside their own retry loops
            // (`_check_cancel` before each attempt), so the fake does the same:
            // a cancelled engine must not open a connection at all.
            self.base.check_cancel()?;
            // Stand in for a request that takes time, so the timing assertion
            // can tell "checked cancel, then returned" from "waited".
            if !self.block.is_zero() {
                std::thread::sleep(self.block);
            }
            self.calls.push(prompt.to_string());
            let reply = self
                .replies
                .get(self.calls.len() - 1)
                .cloned()
                .unwrap_or_default();
            Ok(reply)
        }
    }

    #[test]
    fn max_attempts_collapses_in_test_mode() {
        let mut base = EngineBase::new(Provider::Gemini);
        assert_eq!(base.max_attempts(), 4);
        base.set_test_mode(true);
        assert_eq!(base.max_attempts(), 1);
        base.set_test_mode(false);
        assert_eq!(base.max_attempts(), 4);
    }

    #[test]
    fn note_request_counts_and_notifies() {
        // `test_quota_guard_3518.py`: the page pipeline's `on_requests` sees
        // every real attempt, in order — `[1, 2]` for two attempts.
        let mut base = EngineBase::new(Provider::OpenAi);
        let seen = std::sync::Arc::new(Mutex::new(Vec::new()));
        let sink = std::sync::Arc::clone(&seen);
        base.set_on_request(Box::new(move |count| sink.lock().unwrap().push(count)));
        base.note_request();
        base.note_request();
        assert_eq!(base.request_count(), 2);
        assert_eq!(*seen.lock().unwrap(), vec![1, 2]);
    }

    #[test]
    fn check_cancel_raises_when_the_caller_stops() {
        let mut base = EngineBase::new(Provider::Anthropic);
        base.check_cancel().expect("no callback means keep going");
        base.set_should_continue(Box::new(|| false));
        assert!(base.check_cancel().unwrap_err().is_cancelled());
        base.set_should_continue(Box::new(|| true));
        assert!(base.check_cancel().is_ok());
    }

    #[test]
    fn sleep_cancellable_wakes_on_cancel() {
        // 3.5.20: a 30s sleep must not hold the UI when the user stops.
        let cancelled = std::sync::Arc::new(AtomicUsize::new(0));
        let flag = std::sync::Arc::clone(&cancelled);
        let mut base = EngineBase::new(Provider::Gemini);
        base.set_should_continue(Box::new(move || flag.load(Ordering::Relaxed) == 0));
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            cancelled.store(1, Ordering::Relaxed);
        });
        let started = Instant::now();
        let outcome = base.sleep_cancellable(30);
        assert!(outcome.unwrap_err().is_cancelled());
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn run_cancellable_runs_inline_without_callbacks() {
        let mut base = EngineBase::new(Provider::Gemini);
        let out = base
            .run_cancellable(None, || -> Result<usize> { Ok(7) })
            .expect("inline path");
        assert_eq!(out, 7);
    }

    #[test]
    fn run_cancellable_abandons_a_blocking_request() {
        // The request takes 30s; cancel after 200ms and expect `Cancelled`
        // back well inside a second, not after the request finishes.
        let flag = std::sync::Arc::new(AtomicUsize::new(0));
        let stop = std::sync::Arc::clone(&flag);
        let mut base = EngineBase::new(Provider::OpenAi);
        base.set_should_continue(Box::new(move || flag.load(Ordering::Relaxed) == 0));
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            stop.store(1, Ordering::Relaxed);
        });
        let started = Instant::now();
        let outcome = base.run_cancellable(None, || -> Result<String> {
            std::thread::sleep(Duration::from_secs(30));
            Ok("late".to_string())
        });
        assert!(outcome.unwrap_err().is_cancelled());
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn run_cancellable_soft_deadline_is_a_504() {
        let mut base = EngineBase::new(Provider::Gemini);
        base.set_should_continue(Box::new(|| true));
        let outcome =
            base.run_cancellable(Some(Duration::from_millis(120)), || -> Result<String> {
                std::thread::sleep(Duration::from_secs(30));
                Ok("late".to_string())
            });
        let err = outcome.unwrap_err();
        assert!(err.is_transient());
        assert_eq!(err.transient_code(), Some(504));
        assert_eq!(err.message(), msg("model_busy"));
    }

    #[test]
    fn run_cancellable_propagates_the_worker_error() {
        let mut base = EngineBase::new(Provider::Gemini);
        base.set_should_continue(Box::new(|| true));
        let err = base
            .run_cancellable(None, || -> Result<String> { Err(Error::quota("gone")) })
            .unwrap_err();
        assert!(err.is_quota());
    }

    #[test]
    fn base_test_reports_success_and_failure() {
        let mut engine = Scripted::new(&["  OK  "], Duration::ZERO);
        let (ok, message) = engine.test().expect("not cancelled");
        assert!(ok);
        assert!(message.contains("OK"), "{message}");

        let mut engine = Scripted::new(&["   "], Duration::ZERO);
        let (ok, message) = engine.test().expect("not cancelled");
        assert!(ok);
        // An empty reply is still a successful connection, and the placeholder
        // is localised.
        assert!(message.contains("(خالی)"), "{message}");
    }

    /// 3.5.20 at the `Engine` level: a cancelled engine opens no connection.
    /// `Engine::test` calls `generate` directly — like Python's
    /// `BaseEngine.test` — so the cancel check belongs to the engine, exactly
    /// where the real engines' retry loops call `_check_cancel` before each
    /// attempt. [`Scripted`] records the prompt only after that check, so an
    /// empty `calls()` proves the request never started.
    #[test]
    fn a_cancelled_engine_never_starts_a_request() {
        let mut engine = Scripted::new(&["OK"], Duration::from_millis(30));
        engine.base_mut().set_should_continue(Box::new(|| false));
        let started = Instant::now();
        assert!(engine.test().unwrap_err().is_cancelled());
        assert!(engine.calls().is_empty(), "{:?}", engine.calls());
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn base_test_failure_carries_the_detail() {
        #[derive(Debug)]
        struct Failing;
        impl Engine for Failing {
            fn base(&self) -> &EngineBase {
                unreachable!("never read")
            }
            fn base_mut(&mut self) -> &mut EngineBase {
                unreachable!("never read")
            }
            fn provider(&self) -> Provider {
                Provider::Gemini
            }
            fn as_any(&self) -> Option<&dyn Any> {
                Some(self)
            }
            fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
                Some(self)
            }
            fn generate(
                &mut self,
                _prompt: &str,
                _system: Option<&str>,
                _image: Option<&[u8]>,
                _json: bool,
                _delta: Option<&mut dyn FnMut(&str)>,
            ) -> Result<String> {
                Err(Error::msg("boom"))
            }
        }
        let (ok, message) = Failing.test().expect("not cancelled");
        assert!(!ok);
        assert!(message.contains("boom"), "{message}");
    }

    #[test]
    fn fallback_notice_is_read_once() {
        let mut base = EngineBase::new(Provider::Gemini);
        base.set_last_used_model("gemini-3.6-flash");
        base.fallback_notice = msg_fmt("gemini_fallback", &[("model", "gemini-3.6-flash")]);
        let before = crate::verify::fallback_notices_popped();
        let first = base.pop_fallback_notice();
        assert!(first.contains("gemini-3.6-flash"), "{first}");
        assert_eq!(base.pop_fallback_notice(), "");
        assert_eq!(crate::verify::fallback_notices_popped(), before + 2);
    }

    #[test]
    fn run_stats_default_and_set() {
        let mut base = EngineBase::new(Provider::Gemini);
        assert!(base.last_run_stats().is_none());
        let stats = base.last_run_stats_mut();
        stats.requests = 2;
        stats.route = PageRoute::Text;
        assert_eq!(base.last_run_stats().expect("set").requests, 2);
    }

    #[test]
    fn connection_refused_walks_the_error_chain() {
        // `reqwest::Error` is opaque, so the chain is walked with real
        // requests — see [`probe`].
        assert!(is_connection_refused(&probe::refused()));
        // A timeout is retryable, not a final refusal.
        let timed_out = probe::timeout();
        assert!(timed_out.is_timeout());
        assert!(!is_connection_refused(&timed_out));
    }

    #[test]
    fn loopback_detection() {
        for url in [
            "http://localhost:11434/v1",
            "http://127.0.0.1:8080/v1",
            "http://[::1]:9/v1",
            "http://0.0.0.0:1/v1",
            "HTTPS://LOCALHOST:443/v1",
        ] {
            assert!(is_loopback_url(url), "{url}");
        }
        for url in [
            "https://api.anthropic.com",
            "https://example.invalid/v1",
            "",
            "not a url",
            "http://localhost.example.com/v1",
        ] {
            assert!(!is_loopback_url(url), "{url}");
        }
    }

    #[test]
    fn strip_trailing_slashes_matches_python_rstrip() {
        assert_eq!(
            EngineBase::strip_trailing_slashes("http://x/v1/"),
            "http://x/v1"
        );
        assert_eq!(
            EngineBase::strip_trailing_slashes("http://x/v1///"),
            "http://x/v1"
        );
        assert_eq!(
            EngineBase::strip_trailing_slashes("  http://x/v1  "),
            "http://x/v1"
        );
        assert_eq!(EngineBase::strip_trailing_slashes(""), "");
    }

    #[test]
    fn make_engine_dispatches_on_provider() {
        let mut cfg = Config::default();
        cfg.provider = Provider::Gemini;
        cfg.api_key = "k".to_string();
        let engine = make_engine(&cfg, None).expect("gemini");
        assert_eq!(engine.provider(), Provider::Gemini);
        assert_eq!(engine.provider_name(), "gemini");

        cfg.provider = Provider::OpenAi;
        cfg.model = "m".to_string();
        let engine = make_engine(&cfg, None).expect("openai");
        assert_eq!(engine.provider(), Provider::OpenAi);

        cfg.provider = Provider::Anthropic;
        cfg.api_key = "sk-ant".to_string();
        cfg.model = "claude-opus-5-5".to_string();
        let engine = make_engine(&cfg, None).expect("anthropic");
        assert_eq!(engine.provider(), Provider::Anthropic);
        assert_eq!(engine.base().last_used_model(), "");
    }

    #[test]
    fn make_engine_missing_key_is_a_translation_error() {
        let mut cfg = Config::default();
        cfg.api_key = String::new();
        let err = make_engine(&cfg, None).unwrap_err();
        assert_eq!(err.message(), msg("gemini_key_missing"));

        cfg.provider = Provider::Anthropic;
        let err = make_engine(&cfg, None).unwrap_err();
        assert_eq!(err.message(), msg("anthropic_key_missing"));
    }

    #[test]
    fn make_engine_anthropic_never_inherits_the_gemini_model() {
        let mut cfg = Config::default();
        cfg.provider = Provider::Anthropic;
        cfg.api_key = "sk-ant".to_string();
        // A raw config carries the Gemini default: that is not a Claude ID.
        cfg.model = crate::config::GEMINI_DEFAULT_MODEL.to_string();
        let engine = make_engine(&cfg, None).expect("anthropic");
        let anthropic = downcast_anthropic(&engine);
        assert_eq!(anthropic.model(), crate::config::ANTHROPIC_DEFAULT_MODEL);
        assert_eq!(anthropic.base_url(), crate::config::ANTHROPIC_API_BASE_URL);
    }

    #[test]
    fn make_engine_anthropic_custom_gateway_is_kept() {
        let mut cfg = Config::default();
        cfg.provider = Provider::Anthropic;
        cfg.api_key = "sk-ant".to_string();
        cfg.model = "claude-sonnet-5-5".to_string();
        cfg.anthropic_base_mode = "custom".to_string();
        cfg.base_url = "https://gateway.example.com/".to_string();
        let engine = make_engine(&cfg, None).expect("anthropic");
        assert_eq!(
            downcast_anthropic(&engine).base_url(),
            "https://gateway.example.com"
        );
    }

    #[test]
    fn make_engine_openai_loopback_never_becomes_anthropic_endpoint() {
        let mut cfg = Config::default();
        cfg.provider = Provider::Anthropic;
        cfg.api_key = "sk-ant".to_string();
        cfg.model = "claude-sonnet-5-5".to_string();
        cfg.anthropic_base_mode = "custom".to_string();
        cfg.base_url = crate::config::OPENAI_LOOPBACK_BASE_URL.to_string();
        let engine = make_engine(&cfg, None).expect("anthropic");
        assert_eq!(
            downcast_anthropic(&engine).base_url(),
            crate::config::ANTHROPIC_API_BASE_URL
        );
    }

    #[test]
    fn make_engine_gemini_drops_the_loopback_endpoint() {
        let mut cfg = Config::default();
        cfg.provider = Provider::Gemini;
        cfg.api_key = "k".to_string();
        cfg.base_url = crate::config::OPENAI_LOOPBACK_BASE_URL.to_string();
        cfg.gemini_proxy = "http://proxy:3128".to_string();
        let engine = make_engine(&cfg, None).expect("gemini");
        let gemini = downcast_gemini(&engine);
        // The OpenAI default endpoint is not a Gemini gateway, so it is
        // dropped: `GeminiEngine` receives a blank base and substitutes the
        // official endpoint itself.
        assert_eq!(
            gemini.base_url(),
            crate::engines::gemini::GEMINI_API_BASE_URL
        );
        // `proxy_url = None` keeps the historical behaviour: Gemini alone
        // reads `gemini_proxy`.
        assert_eq!(gemini.proxy_url(), "http://proxy:3128");
    }

    #[test]
    fn make_engine_explicit_proxy_wins_for_every_provider() {
        let mut cfg = Config::default();
        cfg.provider = Provider::OpenAi;
        cfg.api_key = "k".to_string();
        cfg.model = "m".to_string();
        cfg.gemini_proxy = "http://gemini-only:3128".to_string();
        let engine = make_engine(&cfg, Some("http://forced:3128")).expect("openai");
        assert_eq!(downcast_openai(&engine).proxy_url(), "http://forced:3128");
    }

    #[test]
    fn indicator_assets_are_created_once() {
        let dir = tempfile::tempdir().expect("temp dir");
        crate::config::set_config_base(Some(dir.path().to_path_buf()));
        let (check, radio, up, down) = ensure_indicator_assets();
        let check = check.expect("check.png");
        assert!(check.ends_with("check.png"), "{check}");
        assert!(radio.is_some() && up.is_some() && down.is_some());
        // Forward slashes, as Python's `replace("\\", "/")` produced.
        assert!(!check.contains('\\'));
        assert!(std::path::Path::new(&check).is_file());
        let bytes = std::fs::read(&check).expect("read png");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        // Second call is a no-op: the files already exist.
        let (check2, ..) = ensure_indicator_assets();
        assert_eq!(check2.as_deref(), Some(check.as_str()));
        crate::config::set_config_base(None);
    }
}
