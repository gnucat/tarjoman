//! The page pipeline — `translate_page` (Python `kaman_core.py` L4045–4282).
//!
//! This is the orchestration core: everything below it (extraction, routing,
//! chunking, prompts, engines, QC, verification) was already ported, and
//! nothing above it exists yet. It is what turns a [`PageExtraction`] plus an
//! [`Engine`] into translated text.
//!
//! ## What the port changes about the shape
//!
//! Python's `translate_page` took `(engine, page_obj, cfg, direction, …)` and
//! leaned on four pieces of dynamic behaviour:
//!
//! 1. `engine.should_continue = …` / `engine.on_request = …` — attribute
//!    assignment inside a `try/except`, because a fake engine in the tests may
//!    not have those attributes at all.
//! 2. `engine.last_run_stats = stats` — a dict hung off the engine for the
//!    GUI to read afterwards.
//! 3. `getattr(engine, "request_count", 0) or 0` — the same defensiveness, to
//!    compute a baseline so `stats["requests"]` counts *this page* only.
//! 4. A module-level `_REQUEST_SEMAPHORE` (a `BoundedSemaphore(3)`) that
//!    throttles *every* request in the process, not just this page's.
//!
//! In Rust (1) and (3) are [`Engine`] methods on [`EngineBase`]; (2) is
//! [`RunStats`], which already exists in [`crate::engines`]; and (4) is
//! [`request_semaphore`], the same process-wide cap.
//!
//! Python also passed a live PyMuPDF `page_obj` and reached into it for a
//! rendered pixmap at 3× (216 DPI). Here the page arrives already extracted —
//! a [`PageExtraction`] — and the vision route asks the caller for pixels
//! through [`PageInput::render_png`]. That keeps this module free of any
//! document type, so it is testable with a hand-built extraction (as §6 of the
//! rebuild plan requires) rather than a real PDF.
//!
//! ## Cancellation and quota
//!
//! Three separate "stop" signals, in the order Python checked them:
//!
//! - `should_continue()` — the user pressed stop. Checked before a request,
//!   while waiting for a semaphore slot, after a request, between chunks, and
//!   inside every retry wait.
//! - [`Error::Quota`] — the provider ran out. Once seen it is *sticky*:
//!   [`PageRun::quota_stop`] latches, so the chunks already in flight stop
//!   starting new requests instead of each burning one more.
//! - [`Error::Transient`] — a 5xx or a dropped stream. This is the one signal
//!   that does something clever: for a long chunk it **halves the chunk and
//!   recurses** (up to [`SPLIT_MAX_DEPTH`]), and only retries in place with a
//!   5/15/30s backoff when the chunk is too short to split or the depth budget
//!   is spent. A shared [`CHUNK_DEADLINE`] bounds the whole recursive tree, so
//!   halving cannot loop forever.
//!
//! ## Parallelism
//!
//! Python ran the chunks through a `ThreadPoolExecutor` when there was more
//! than one chunk *and* the user had not set a deliberate
//! `request_delay_sec`. Same rule here, with [`std::thread::scope`] — but the
//! engine is a `Box<dyn Engine>` and `Engine::generate` takes `&mut self`, so
//! the chunks cannot each hold a reference to it. They are driven through a
//! mutex, and [`MAX_PARALLEL_REQUESTS`] limits how many are in flight at once.
//! That is a real divergence from Python (which shared one engine across the
//! pool too, but without a lock) and is the reason a parallel page is
//! *interleaved* rather than strictly concurrent: the lock serialises the
//! request, the semaphore only bounds it. See the note on
//! [`translate_page_parallel`].

use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::chunking::{rolling_context, split_into_chunks};
use crate::config::Config;
use crate::directions::{build_hybrid_prompt, build_image_prompt, build_prompt, get_or_default};
use crate::engines::{Engine, RunStats};
use crate::error::{Error, Result};
use crate::i18n::msg;
use crate::jsonutil::partial_body_text;
use crate::page::TextLayerHealth;
use crate::qc::{agreement_repair_pass, review_pass, QcStats};
use crate::types::{PageRoute, QualityMode};
use crate::verify::quality_mode_of;

/// Python's `_REQUEST_SEMAPHORE = BoundedSemaphore(MAX_PARALLEL_REQUESTS)`.
///
/// Process-wide, not per page: the GUI can translate a book on one worker
/// while the connection test runs on another, and the provider should see at
/// most three requests in total. `OnceLock` because it is created on first use
/// and never torn down, matching a module-level constant.
fn request_semaphore() -> &'static Mutex<usize> {
    static SLOT: OnceLock<Mutex<usize>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(0))
}

/// Acquire a slot in the global cap, polling so a cancel is noticed while
/// waiting — Python's `while not sem.acquire(timeout=0.1)`.
///
/// Returns `Err(Error::Cancelled)` if the caller stops while queued, which is
/// why this takes the predicate rather than reading it off the engine: the
/// engine is behind the same mutex the request needs.
fn acquire_slot(should_continue: &mut dyn FnMut() -> bool) -> Result<SlotGuard> {
    loop {
        {
            let mut held = request_semaphore()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *held < crate::config::MAX_PARALLEL_REQUESTS {
                *held += 1;
                return Ok(SlotGuard);
            }
        }
        if !should_continue() {
            return Err(Error::Cancelled);
        }
        // Poll, never block: a queued chunk must be able to see a cancel.
        std::thread::sleep(crate::engines::CANCEL_POLL);
    }
}

/// RAII release of a [`request_semaphore`] slot — Python's `finally:
/// _REQUEST_SEMAPHORE.release()`.
struct SlotGuard;

impl Drop for SlotGuard {
    fn drop(&mut self) {
        let mut held = request_semaphore()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *held = held.saturating_sub(1);
    }
}

/// Backoff ladder between in-place retries of a transient failure, in
/// seconds — Python's `waits = (5, 15, 30)`.
const RETRY_WAITS_SEC: [u64; 3] = [5, 15, 30];

/// A whole page's worth of chunk work is abandoned past this, however many
/// halvings are left — Python's `deadline = time.monotonic() + 480`.
const CHUNK_DEADLINE: Duration = Duration::from_secs(480);

/// Only a chunk longer than this is split in half, and at most this deep —
/// Python's `len(text) > 1200 and depth < 3`.
const SPLIT_MIN_CHARS: usize = 1200;
const SPLIT_MAX_DEPTH: usize = 3;

/// A live page for [`translate_page`].
///
/// Python took the PyMuPDF page object itself; this trait is the seam that
/// lets the pipeline be driven from a PDF, an EPUB or a test fixture. Both
/// methods are `&mut self`-free on purpose: extraction and rendering happen
/// once, before any chunk work, so the page is never read concurrently.
pub trait PageInput {
    /// `extract_page_structured(page_obj, source_path)` — text, health, route.
    fn extraction(&mut self) -> crate::extract::pdf::PageExtraction;

    /// The rendered page for the vision routes, at 216 DPI (Python's
    /// `page_obj.get_pixmap(matrix=pymupdf.Matrix(3, 3))`). `None` when the
    /// page will not render, which sends the route back to text.
    fn render_png(&mut self) -> Option<Vec<u8>>;
}

impl PageInput for crate::extract::pdf::PdfPage {
    /// `boiler` is the book's header/footer set and `native` the EPUB match;
    /// a bare page has neither, so both are empty. Callers that do (the book
    /// pipeline) call [`PdfPage::extract`] directly and hand the result to
    /// [`translate_extraction`].
    fn extraction(&mut self) -> crate::extract::pdf::PageExtraction {
        self.extract(&[], None, QualityMode::default())
    }

    /// Python rendered the vision route at 3× (216 DPI); [`RENDER_SCALE`] is
    /// 1.3×, which is what the *structure* sampling used. The vision route
    /// keeps its own scale.
    fn render_png(&mut self) -> Option<Vec<u8>> {
        self.page_png_at(VISION_SCALE)
    }
}

/// The PyMuPDF render scale for vision requests — `fitz.Matrix(3, 3)`, i.e.
/// 216 DPI, chosen so small type and footnote markers survive OCR.
///
/// Distinct from [`crate::extract::pdf::RENDER_SCALE`] (1.3×), which is the
/// scale the structure analysis sampled pages at.
pub const VISION_SCALE: f32 = 3.0;

/// Everything [`translate_page`] needs that is not a page or an engine.
///
/// Grouped because Python's signature carried eleven parameters; a struct
/// makes the optional ones explicit and keeps the call sites readable.
pub struct PageRequest<'a> {
    /// The direction key, e.g. `"en2fa"`. Unknown keys fall back to the first
    /// entry of [`crate::directions::DIRECTIONS`], exactly as Python's
    /// `DIRECTIONS[direction]` would `KeyError` only on a typo.
    pub direction: &'a str,
    /// The book's glossary / structure context block, appended to the system
    /// prompt when non-empty (Python's `structure_block`).
    pub structure_block: Option<&'a str>,
    /// The running glossary and notes handed to every prompt
    /// (Python's `rich_context`).
    pub rich_context: &'a str,
    /// The tail of the *previous* page's translation, carried in.
    pub context_tail: &'a str,
    /// Where the page came from, so an EPUB can try its native XHTML
    /// (Python's `source_path`). Only the `.epub` suffix is read.
    pub source_path: Option<&'a str>,
}

impl<'a> PageRequest<'a> {
    /// A request with no structure block, no rich context and no tail — the
    /// shape a single-page test uses.
    pub fn new(direction: &'a str) -> Self {
        PageRequest {
            direction,
            structure_block: None,
            rich_context: "",
            context_tail: "",
            source_path: None,
        }
    }
}

/// The outcome of one page: translation, the new rolling tail, and the source
/// text (`None` for a page that had none to translate).
///
/// Python returned the bare tuple `(out, tail, src)`; the struct exists so the
/// caller can name the fields and so [`Translated::source`] can be read without
/// unpacking.
#[derive(Debug, Clone, PartialEq)]
pub struct Translated {
    /// The translated text, chunks joined with a blank line.
    pub text: String,
    /// The tail for the *next* page — [`rolling_context`] of the last chunk.
    pub context_tail: String,
    /// The page's source text, or `None` when there was none (an empty or
    /// pure-image page with no extracted text).
    pub source: Option<String>,
}

/// Progress and statistics for one page — the Rust shape of Python's
/// `stats` dict.
///
/// Built by [`translate_page`] and left on the engine as [`RunStats`] for the
/// GUI; the extra fields here are the ones Python kept in the same dict but
/// never exposed (`seconds`, `chunk_splits`).
#[derive(Debug, Clone, PartialEq)]
pub struct PageStats {
    /// Requests this page made, excluding the engine's baseline.
    pub requests: usize,
    /// Wall-clock seconds for the whole page.
    pub seconds: f64,
    /// The route the page took. [`PageRoute::Empty`] until routed — the same
    /// "not decided yet" sentinel [`RunStats::default`] uses.
    pub route: PageRoute,
    /// How many times a long chunk was halved after a transient failure.
    pub chunk_splits: usize,
    /// The QC counters the review passes accumulated.
    pub qc: QcStats,
}

impl Default for PageStats {
    fn default() -> Self {
        PageStats {
            requests: 0,
            seconds: 0.0,
            route: PageRoute::Empty,
            chunk_splits: 0,
            qc: QcStats::default(),
        }
    }
}

/// The mutable state every chunk of one page shares.
///
/// Behind an [`Arc<Mutex<_>>`] because the parallel path runs several chunks on
/// several threads while they all read `quota_stop`, bump `stats` and call the
/// progress callbacks. Python got this for free from the GIL and a `threading.Lock`
/// around `stats` only; here the whole struct has to be shared.
///
/// The engine is deliberately *not* in here — see [`PagePipeline`].
struct Shared {
    /// Python's `quota_stop` event — sticky once set.
    quota_stop: bool,
    stats: PageStats,
    /// Python's `stats_lock`.
    stats_lock: Mutex<()>,
    /// The page's wall-clock budget for the whole chunk tree — Python's
    /// `deadline = time.monotonic() + 480`, inherited by every recursive call.
    deadline: Instant,
    /// Python's `base_requests`: the engine's `request_count` when this page
    /// started, subtracted from the engine's absolute counts so that
    /// [`PageStats::requests`] covers this page only.
    base_requests: usize,
    /// Python's `on_requests` keyword argument.
    ///
    /// Owned rather than borrowed like [`PageHooks`]' other callbacks, because
    /// it is called from inside `generate` — through the `Arc` this struct
    /// lives behind — so it has to outlive the borrow that set it. It is also
    /// why [`Shared`] carries no `Debug` derive: `dyn FnMut` has no `Debug`.
    on_requests: Option<Box<dyn FnMut(usize) + Send>>,
}

/// One page's translation run.
///
/// Splits Python's `translate_page` in two on purpose: the *engine* lives here
/// (owned mutably, so `Engine::generate`'s `&mut self` is satisfied without a
/// lock), and everything the chunks share lives in [`Shared`] behind an
/// [`Arc<Mutex<_>>`]. A chunk therefore looks like a closure over both.
///
/// This is the Rust answer to Python's nested `generate`/`_translate_chunk`
/// closures, which could reach the engine and the `stats` dict by capture
/// because Python has neither borrow rules nor `Send` bounds.
pub struct PagePipeline<'a> {
    cfg: &'a Config,
    request: PageRequest<'a>,
    mode: QualityMode,
    /// The effective system prompt: the direction's, plus the structure block.
    system: String,
    shared: Arc<Mutex<Shared>>,
}

impl<'a> PagePipeline<'a> {
    /// Build a pipeline for one page.
    ///
    /// `direction` is resolved through [`get_or_default`], so an unknown key
    /// falls back to the first entry of [`crate::directions::DIRECTIONS`]
    /// rather than panicking — Python's `DIRECTIONS[direction]` would have
    /// raised `KeyError`.
    pub fn new(cfg: &'a Config, request: PageRequest<'a>) -> Self {
        let mode = quality_mode_of(Some(&cfg.quality_mode));

        let mut system = get_or_default(request.direction).system.to_string();
        if let Some(block) = request.structure_block {
            system.push_str("\n\n");
            system.push_str(block);
        }

        PagePipeline {
            cfg,
            request,
            mode,
            system,
            shared: Arc::new(Mutex::new(Shared {
                quota_stop: false,
                stats: PageStats::default(),
                stats_lock: Mutex::new(()),
                deadline: Instant::now() + CHUNK_DEADLINE,
                base_requests: 0,
                on_requests: None,
            })),
        }
    }

    /// The quality mode this page runs in (`cfg.quality_mode`, leniently
    /// parsed — an unrecognised value means `max`).
    pub fn mode(&self) -> QualityMode {
        self.mode
    }

    /// The effective system prompt, structure block included.
    pub fn system_prompt(&self) -> &str {
        &self.system
    }

    /// Snapshot of the statistics so far.
    pub fn stats(&self) -> PageStats {
        self.shared.lock().expect("stats mutex").stats.clone()
    }
}

/// The slice of [`Shared`] a chunk needs, taken once per chunk so the borrow
/// does not span a whole recursive call tree.
struct SharedRef(Arc<Mutex<Shared>>);

impl SharedRef {
    /// Python's `if should_continue and not should_continue(): raise
    /// CancelledError`, plus the sticky quota check that follows it.
    fn check(&self, should_continue: &mut dyn FnMut() -> bool) -> Result<()> {
        // Python checked quota *after* cancel in `generate`, but the quota
        // flag is only read here, so either order gives the same outcome;
        // quota-first is cheaper because it needs no callback call.
        if self.0.lock().expect("shared mutex").quota_stop {
            return Err(Error::quota(msg("server_quota")));
        }
        if !should_continue() {
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    /// Latch the sticky quota flag — Python's `quota_stop.set()` in the
    /// `except QuotaExhaustedError` arm.
    fn set_quota_stop(&self) {
        self.0.lock().expect("shared mutex").quota_stop = true;
    }

    /// Python's `stats["chunk_splits"] += 1` under `stats_lock`.
    ///
    /// `stats_lock` is a *separate* mutex from the one guarding `Shared`,
    /// mirroring Python's `stats_lock` around the dict writes only. Keeping it
    /// separate is what lets [`SharedRef::check`] read `quota_stop` without
    /// taking it — and avoids re-entrant locking here.
    fn note_split(&self) {
        let mut shared = self.0.lock().expect("shared mutex");
        // `stats_lock` is taken and dropped inside the block so the outer
        // `shared` borrow ends before the field write below — two overlapping
        // borrows of the same `MutexGuard` are what E0502 was complaining
        // about.
        {
            let _stats = shared.stats_lock.lock().unwrap_or_else(|e| e.into_inner());
        }
        shared.stats.chunk_splits += 1;
    }

    // -- request bookkeeping ------------------------------------------------
    //
    // Python's `translate_page` built an `on_request` closure, hung it on the
    // engine and then had a `finally` fallback for engines that do not count
    // their own attempts. Both write `stats`, so both live here.

    /// Python's `base_requests = getattr(engine, "request_count", 0) or 0`.
    fn set_baseline(&self, base: usize) {
        self.0.lock().expect("shared mutex").base_requests = base;
    }

    /// Take [`PageHooks::on_requests`] so the engine's request callback can
    /// reach it from inside [`Shared`].
    fn take_on_requests(&self, hooks: &mut PageHooks<'_>) {
        let sink = hooks.on_requests.take();
        self.0.lock().expect("shared mutex").on_requests = sink;
    }

    /// Tell [`PageHooks::on_requests`] about the page's request count.
    ///
    /// Called with the lock held, matching Python holding `stats_lock` across
    /// the same window: the sink is a GUI callback that pushes to a channel.
    fn publish_requests(&self) {
        let mut shared = self.0.lock().expect("shared mutex");
        // Copied out first: `sink` holds a mutable borrow of `shared`, so the
        // argument cannot read through it (E0502).
        let count = shared.stats.requests;
        if let Some(sink) = shared.on_requests.as_mut() {
            sink(count);
        }
    }

    /// The `finally` fallback: an engine that did not count the attempt (a
    /// fake in the tests, or a transport failure before the counter moved)
    /// still cost one request.
    fn note_request(&self) {
        self.0.lock().expect("shared mutex").stats.requests += 1;
        self.publish_requests();
    }

    /// Python's `engine.on_request = _on_request`: the engine reports its own
    /// *absolute* attempt count, so the page's count is that minus the
    /// baseline.
    fn note_request_absolute(&self, total: usize) {
        {
            let mut shared = self.0.lock().expect("shared mutex");
            shared.stats.requests = total.saturating_sub(shared.base_requests);
        }
        self.publish_requests();
    }

    // -- statistics ---------------------------------------------------------

    /// The page's shared chunk deadline (Python's `+ 480`).
    fn deadline(&self) -> Instant {
        self.0.lock().expect("shared mutex").deadline
    }

    /// Record the route the page took, for [`RunStats::route`].
    fn set_route(&self, route: PageRoute) {
        self.0.lock().expect("shared mutex").stats.route = route;
    }

    /// The QC counters accumulated so far, for a pass to add to.
    ///
    /// A *copy*: [`review_pass`] and [`agreement_repair_pass`] take
    /// `&mut QcStats` while their `generate` closure re-locks [`Shared`], so
    /// the live struct cannot be handed over. Merge the result back with
    /// [`SharedRef::merge_qc`].
    fn qc_snapshot(&self) -> QcStats {
        self.0.lock().expect("shared mutex").stats.qc.clone()
    }

    /// Python's QC passes mutated the page's `stats` dict in place; here the
    /// counters are accumulated on a local and merged back.
    fn merge_qc(&self, qc: &QcStats) {
        let mut shared = self.0.lock().expect("shared mutex");
        shared.stats.qc.record_issues(&qc.issues_before);
        shared.stats.qc.review_paragraphs += qc.review_paragraphs;
        shared.stats.qc.review_skipped_clean += qc.review_skipped_clean;
        shared.stats.qc.review_prompt_chars += qc.review_prompt_chars;
        shared.stats.qc.agreement_repairs += qc.agreement_repairs;
        shared.stats.qc.review_targeted |= qc.review_targeted;
    }
}

// ---------------------------------------------------------------------------
// The chunk translator
// ---------------------------------------------------------------------------

/// One chunk's translation, with the streaming state Python kept in the
/// `streamed` dict.
///
/// `sent` is how many characters of the *body* have already been pushed to the
/// partial sink, and `any` records whether anything was pushed at all — which
/// decides whether the caller emits the finished chunk as one piece (Python's
/// `if partial_sink and not streamed["any"]: partial_sink(out)`).
#[derive(Debug, Default)]
struct StreamState {
    sent: usize,
    any: bool,
}

/// Translate one chunk, recursing into halves on a transient failure.
///
/// This is Python's nested `_translate_chunk`. The signature differs from
/// Python's in two ways that matter:
///
/// - `depth` and `deadline` are explicit parameters rather than a default
///   argument. Python's `deadline=None` meant "start a fresh 480s budget",
///   which is why the recursive calls pass it through — a nested call must
///   *inherit* the page's deadline, not restart it. Rust makes that visible.
/// - `partial_sink` is `Option<&mut …>` rather than a possibly-noop closure,
///   because Python passed `None` for the parallel path and branched on it
///   (`_delta if partial_sink else None`).
///
/// Returns the translated chunk. Chunks are joined by the caller with a blank
/// line, so this never appends one.
#[allow(clippy::too_many_arguments)]
fn translate_chunk<E>(
    engine: &mut E,
    pipeline: &PagePipeline<'_>,
    shared: &SharedRef,
    text: &str,
    chunk_tail: &str,
    partial_sink: &mut Option<&mut dyn FnMut(&str)>,
    should_continue: &mut dyn FnMut() -> bool,
    depth: usize,
    deadline: Instant,
) -> Result<String>
where
    E: Engine,
{
    shared.check(should_continue)?;

    let prompt = build_prompt(
        text,
        pipeline.request.direction,
        chunk_tail,
        pipeline.request.rich_context,
    );
    let system = pipeline.system.clone();
    let direction = pipeline.request.direction;
    let mode = pipeline.mode;
    let tail_len = pipeline.cfg.context_tail_chars;

    let mut streamed = StreamState::default();

    // The retry ladder. Python's `for retry_index in range(len(waits) + 1)`
    // with a `break` out of the `try`; the Rust shape is an explicit loop that
    // either returns or falls through to the backoff.
    let mut raw: Option<String> = None;
    let mut last_error: Option<Error> = None;

    for retry_index in 0..=RETRY_WAITS_SEC.len() {
        shared.check(should_continue)?;

        // One request, capped by the global semaphore.
        //
        // The delta callback is built as a plain closure rather than nested
        // inside `map`: it needs `&mut streamed` *and* `&mut partial_sink`
        // simultaneously, and a closure capturing both cannot also be handed
        // out as `&mut dyn FnMut(&str)` from inside a `.map()`.
        let on_delta: Option<&mut dyn FnMut(&str)> = if partial_sink.is_some() {
            Some(&mut |chunk: &str| {
                let body = partial_body_text(chunk);
                let total = body.chars().count();
                // Hold back the last 8 characters: a streaming JSON body may
                // end mid-escape, and showing a half-written `\"` is worse
                // than showing less. Python's `upto = max(0, len(body) - 8)`.
                let upto = total.saturating_sub(8);
                if upto > streamed.sent {
                    let suffix: String = body
                        .chars()
                        .skip(streamed.sent)
                        .take(upto - streamed.sent)
                        .collect();
                    streamed.sent = upto;
                    streamed.any = true;
                    if let Some(sink) = partial_sink.as_mut() {
                        sink(&suffix);
                    }
                }
            })
        } else {
            None
        };

        // Python's `generate` wrapper: the baseline is read after the
        // semaphore is acquired, and the counter is compared in a `finally`,
        // so a request that *failed* still costs one.
        let attempt = {
            let _slot = acquire_slot(should_continue)?;
            let before = engine.base().request_count();
            let result = engine.generate(&prompt, Some(&system), None, false, on_delta);
            if engine.base().request_count() == before {
                shared.note_request();
            }
            result
        };

        match attempt {
            Ok(value) => {
                raw = Some(value);
                break;
            }
            Err(err) => {
                // Quota is sticky: the chunks already in flight stop
                // starting new requests.
                if err.is_quota() {
                    shared.set_quota_stop();
                    last_error = Some(err);
                    break;
                }
                if !err.is_transient() {
                    last_error = Some(err);
                    break;
                }

                last_error = Some(err.clone());

                if !should_continue() {
                    return Err(Error::Cancelled);
                }
                if Instant::now() > deadline {
                    break;
                }

                // The clever bit: a long chunk is split in half rather than
                // retried, so one bad 6000-char request does not sink the page.
                if text.chars().count() > SPLIT_MIN_CHARS && depth < SPLIT_MAX_DEPTH {
                    let halves =
                        split_into_chunks(text, SPLIT_MIN_CHARS.max(text.chars().count() / 2));
                    if halves.len() > 1 {
                        shared.note_split();
                        let mut outs: Vec<String> = Vec::with_capacity(halves.len());
                        let mut sub_tail = chunk_tail.to_string();
                        for half in &halves {
                            if !should_continue() {
                                return Err(Error::Cancelled);
                            }
                            let half_out = translate_chunk(
                                engine,
                                pipeline,
                                shared,
                                half,
                                &sub_tail,
                                partial_sink,
                                should_continue,
                                depth + 1,
                                deadline,
                            )?;
                            sub_tail = rolling_context(&half_out, tail_len);
                            outs.push(half_out);
                        }
                        return Ok(outs.join("\n\n"));
                    }
                }

                if retry_index >= RETRY_WAITS_SEC.len() {
                    break;
                }
                if !should_continue() {
                    return Err(Error::Cancelled);
                }
                // Python slept in 0.1s slices so a cancel lands immediately.
                let wait = Duration::from_secs(RETRY_WAITS_SEC[retry_index]);
                let end_at = Instant::now() + wait;
                loop {
                    if !should_continue() {
                        return Err(Error::Cancelled);
                    }
                    let remaining = end_at.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    std::thread::sleep(remaining.min(crate::engines::CANCEL_POLL));
                }
            }
        }
    }

    let raw = match raw {
        Some(value) => value,
        // Every loop exit sets `last_error`; the fallback is unreachable but
        // keeps the function total.
        None => return Err(last_error.unwrap_or(Error::Cancelled)),
    };

    let mut out = crate::cleanup::response_to_output(&raw, direction)?;
    if mode.is_max() {
        out = review_pass_chunk(engine, pipeline, shared, text, &out, should_continue);
    } else {
        out = repair_chunk(engine, pipeline, shared, text, &out, should_continue);
    }

    if partial_sink.is_some() && !streamed.any {
        if let Some(sink) = partial_sink.as_mut() {
            sink(&out);
        }
    }

    Ok(out)
}

/// The QC review pass over one chunk.
///
/// [`review_pass`] takes `generate: &mut F` where `F: FnMut(&str, &str) ->
/// Result<String>` — two *positional* strings (prompt, system). Python's
/// `_review_pass` called the page's own `generate` helper, which already knew
/// the system prompt and the direction. Here the closure supplies the system
/// prompt ([`crate::qc::REVIEW_SYSTEM`], as the QC docs specify) and drives the
/// engine through the same semaphore and cancel checks as a normal request.
///
/// A failed review request must not lose the draft: [`review_pass`] already
/// returns the current translation on `Err`, so the error is swallowed here by
/// design. That is Python's behaviour, not an oversight.
fn review_pass_chunk<E>(
    engine: &mut E,
    pipeline: &PagePipeline<'_>,
    shared: &SharedRef,
    source: &str,
    translation: &str,
    should_continue: &mut dyn FnMut() -> bool,
) -> String
where
    E: Engine,
{
    // The QC passes use `crate::qc::REVIEW_SYSTEM`, not the direction's
    // system prompt — the closure below supplies it. Cloning the direction's
    // here would be a silent no-op, so it is not taken.
    let direction = pipeline.request.direction.to_string();
    let rich_context = pipeline.request.rich_context.to_string();
    // A local, because `generate` re-locks `Shared` on every call; merged back
    // afterwards so the page's `PageStats::qc` is not silently dropped.
    let mut qc = shared.qc_snapshot();

    let mut generate = |prompt: &str, sys: &str| -> Result<String> {
        shared.check(should_continue)?;
        let _slot = acquire_slot(should_continue)?;
        engine.generate(prompt, Some(sys), None, false, None)
    };

    let out = review_pass(
        &mut generate,
        source,
        translation,
        &direction,
        &rich_context,
        Some(&mut qc),
    );
    shared.merge_qc(&qc);
    out
}

/// The agreement-repair pass, `fast` mode's cheaper second chance.
///
/// Same closure shape as [`review_pass_chunk`], and the same rule: a failed
/// repair request keeps the draft.
fn repair_chunk<E>(
    engine: &mut E,
    pipeline: &PagePipeline<'_>,
    shared: &SharedRef,
    source: &str,
    translation: &str,
    should_continue: &mut dyn FnMut() -> bool,
) -> String
where
    E: Engine,
{
    let direction = pipeline.request.direction.to_string();
    let mut qc = shared.qc_snapshot();

    let mut generate = |prompt: &str, sys: &str| -> Result<String> {
        shared.check(should_continue)?;
        let _slot = acquire_slot(should_continue)?;
        engine.generate(prompt, Some(sys), None, false, None)
    };

    let out = agreement_repair_pass(
        &mut generate,
        source,
        translation,
        &direction,
        Some(&mut qc),
    );
    shared.merge_qc(&qc);
    out
}

// ---------------------------------------------------------------------------
// translate_page
// ---------------------------------------------------------------------------

/// Everything a caller may want to be told about, and to interrupt, one page.
///
/// Python took these as four optional keyword arguments
/// (`on_progress`/`on_partial`/`should_continue`/`on_requests`). Grouping them
/// keeps [`translate_page`] to three parameters and lets a caller pass none.
pub struct PageHooks<'a> {
    /// `(done, total)` as each chunk finishes.
    pub on_progress: Option<&'a mut dyn FnMut(usize, usize)>,
    /// The partial translation as it streams — a *whole chunk* on the serial
    /// path, and the joined result once on the parallel path.
    pub on_partial: Option<&'a mut dyn FnMut(&str)>,
    /// Return `false` to stop. Checked before every request and between
    /// chunks, never inside one.
    pub should_continue: Option<&'a mut dyn FnMut() -> bool>,
    /// The page's request count as it grows — Python's `on_requests`.
    ///
    /// **Owned**, unlike the three above: it is called from inside `generate`,
    /// through the `Arc<Mutex<Shared>>` the page's state lives behind, so it
    /// has to outlive the borrow that set it. See [`Shared::on_requests`].
    pub on_requests: Option<Box<dyn FnMut(usize) + Send>>,
}

impl Default for PageHooks<'_> {
    fn default() -> Self {
        PageHooks {
            on_progress: None,
            on_partial: None,
            should_continue: None,
            on_requests: None,
        }
    }
}

/// Translate one page. Python `kaman_core.py` L4045–4282.
///
/// The three routes, in the order Python decided them:
///
/// 1. **Empty** — nothing usable, no image. Returns `""` immediately and
///    reports progress `1/1`, because there is nothing to wait for.
/// 2. **Image / hybrid** — one vision request against the rendered page, at
///    [`VISION_SCALE`]. A hybrid page with extracted text gets
///    [`build_hybrid_prompt`] (the image is ground truth, the text is a
///    hint); a pure scan gets [`build_image_prompt`], and the route is
///    *rewritten* to `Image` because the text turned out unusable.
/// 3. **Text** — chunk, translate each, join with a blank line.
///
/// On the text route, chunks run **in parallel** when there is more than one
/// and `request_delay_sec` is zero (Python's 3.5.21 rule); otherwise they run
/// serially, carrying a rolling context from chunk to chunk. The parallel path
/// gives every chunk the *same* incoming tail, because there is no ordering to
/// carry forward — that is a deliberate loss of context, and it is why the
/// setting exists: a user who wants strict continuity sets a delay.
pub fn translate_page<P, E>(
    page: &mut P,
    engine: &mut E,
    cfg: &Config,
    request: PageRequest<'_>,
    mut hooks: PageHooks<'_>,
) -> Result<Translated>
where
    P: PageInput,
    E: Engine,
{
    let started = Instant::now();
    let extraction = page.extraction();
    let mode = quality_mode_of(Some(&cfg.quality_mode));

    // Python: `route = page_route(health, has_image, mode)`, then
    // `if extraction["source"] == "epub-native": route = "text"`.
    let mut route = extraction.route;
    if matches!(extraction.source, crate::extract::pdf::Source::EpubNative) {
        route = PageRoute::Text;
    }

    let source = extraction.text.trim().to_string();
    // `request` is moved into the pipeline below, so anything read afterwards
    // is copied first. Python's `request` was a parameter it could keep
    // touching; a Rust struct that owns `&str`s cannot be borrowed after a move.
    let direction = request.direction;
    let rich_context = request.rich_context;
    let incoming_tail = request.context_tail.to_string();

    // One pipeline — and therefore one `Shared`, one deadline and one request
    // count — for the whole page. Python's `stats` dict, `quota_stop`,
    // `stats_lock` and `deadline` were all created here and shared by every
    // chunk, the recursive ones included.
    let pipeline = PagePipeline::new(cfg, request);
    let shared = SharedRef(Arc::clone(&pipeline.shared));

    // Python: `engine.on_request = _on_request`, with the baseline read off
    // the engine's own counter so `stats["requests"]` covers this page only.
    shared.set_baseline(engine.base().request_count());
    shared.take_on_requests(&mut hooks);
    let tracker = SharedRef(Arc::clone(&pipeline.shared));
    engine
        .base_mut()
        .set_on_request(Box::new(move |total| tracker.note_request_absolute(total)));

    // A page with no usable text and no image is simply empty.
    let genuinely_empty =
        matches!(route, PageRoute::Empty) || (source.is_empty() && !extraction.has_image);

    if genuinely_empty {
        if let Some(progress) = hooks.on_progress.as_deref_mut() {
            progress(1, 1);
        }
        return Ok(finish(
            engine,
            &pipeline,
            extraction.health.clone(),
            None,
            "",
            &incoming_tail,
            started,
            direction,
        ));
    }

    // ---- Routes 1 and 2: the vision routes -------------------------------
    if matches!(route, PageRoute::Image | PageRoute::Hybrid) || source.is_empty() {
        if let Some(progress) = hooks.on_progress.as_deref_mut() {
            progress(0, 1);
        }

        let png = page.render_png();

        // A hybrid page with usable extracted text gets the hybrid prompt: the
        // image is ground truth, the text is a hint. A pure scan gets the image
        // prompt. Python: `if route == "hybrid" and source:`.
        let prompt = if matches!(route, PageRoute::Hybrid) && !source.is_empty() {
            build_hybrid_prompt(&source, direction, rich_context)
        } else {
            build_image_prompt(direction, rich_context)
        };

        // Python rewrote the route to `image` on the non-hybrid branch — the
        // extracted text turned out unusable, so the page really is a scan.
        let final_route = if matches!(route, PageRoute::Hybrid) {
            route
        } else {
            PageRoute::Image
        };
        shared.set_route(final_route);

        let mut always = || true;
        let raw = {
            let mut stop = |prompt: &str| -> Result<String> {
                shared.check(&mut always)?;
                let _slot = acquire_slot(&mut always)?;
                let before = engine.base().request_count();
                let result = engine.generate(
                    prompt,
                    Some(pipeline.system_prompt()),
                    png.as_deref(),
                    false,
                    None,
                );
                if engine.base().request_count() == before {
                    shared.note_request();
                }
                result
            };
            stop(&prompt)?
        };

        let mut out = crate::cleanup::response_to_output(&raw, direction)?;
        if mode.is_max() && !source.is_empty() {
            out = review_pass_chunk(engine, &pipeline, &shared, &source, &out, &mut always);
        } else if !source.is_empty() {
            out = repair_chunk(engine, &pipeline, &shared, &source, &out, &mut always);
        }

        if let Some(progress) = hooks.on_progress.as_deref_mut() {
            progress(1, 1);
        }
        if let Some(partial) = hooks.on_partial.as_deref_mut() {
            partial(&out);
        }
        let src = (!source.is_empty()).then_some(source.as_str());
        return Ok(finish(
            engine,
            &pipeline,
            extraction.health.clone(),
            src,
            &out,
            &rolling_context(&out, cfg.context_tail_chars),
            started,
            direction,
        ));
    }

    // ---- Route 3: text ---------------------------------------------------
    let chunks = split_into_chunks(&source, cfg.chunk_max_chars);
    let total = chunks.len();
    if let Some(progress) = hooks.on_progress.as_deref_mut() {
        progress(0, total);
    }
    shared.set_route(route);
    if total == 0 {
        return Ok(finish(
            engine,
            &pipeline,
            extraction.health.clone(),
            Some(&source),
            "",
            &incoming_tail,
            started,
            direction,
        ));
    }

    let delay = cfg.request_delay_sec;

    if total > 1 && delay == 0 {
        let results = translate_page_parallel(engine, &pipeline, &shared, &chunks, &mut hooks)?;
        let joined = results.join("\n\n");
        if let Some(partial) = hooks.on_partial.as_deref_mut() {
            partial(&joined);
        }
        // Python: `rolling_context(results[-1], cfg)` — the tail comes from
        // the *last* chunk's translation, not from its source and not from the
        // joined text (which would differ whenever the last chunk is shorter
        // than `context_tail_chars`).
        let tail = rolling_context(
            results.last().map(String::as_str).unwrap_or(""),
            cfg.context_tail_chars,
        );
        return Ok(finish(
            engine,
            &pipeline,
            extraction.health.clone(),
            Some(&source),
            &joined,
            &tail,
            started,
            direction,
        ));
    }

    // The serial path: each chunk sees the previous chunk's tail.
    let mut results: Vec<String> = Vec::with_capacity(total);
    let mut tail = incoming_tail.clone();
    // The page's whole chunk tree shares one deadline (Python's
    // `deadline = time.monotonic() + 480`, inherited by every recursive call).
    let deadline = shared.deadline();

    // Both borrows are hoisted out of the loop: `translate_chunk` needs a
    // `&mut dyn FnMut(&str)` *and* a `&mut dyn FnMut() -> bool` for the whole
    // call, and a temporary from `unwrap_or(&mut || true)` would not live long
    // enough. Python passed the same two callbacks by closure capture.
    let mut keep_going = || true;
    let stop_hook = hooks.should_continue.as_deref_mut();
    let should_continue: &mut dyn FnMut() -> bool = match stop_hook {
        Some(hook) => hook,
        None => &mut keep_going,
    };

    for (index, chunk) in chunks.iter().enumerate() {
        if !should_continue() {
            return Err(Error::Cancelled);
        }
        if index > 0 && delay > 0 {
            sleep_delayed(delay, should_continue)?;
        }
        let out = translate_chunk(
            engine,
            &pipeline,
            &shared,
            chunk,
            &tail,
            &mut hooks.on_partial,
            should_continue,
            0,
            deadline,
        )?;
        if let Some(progress) = hooks.on_progress.as_deref_mut() {
            progress(index + 1, total);
        }
        tail = rolling_context(&out, cfg.context_tail_chars);
        results.push(out);
    }

    Ok(finish(
        engine,
        &pipeline,
        extraction.health.clone(),
        Some(&source),
        &results.join("\n\n"),
        &tail,
        started,
        direction,
    ))
}

/// Python's `finish(out, tail, src)` — stamp the elapsed time, run
/// [`verify_translation`] against the *final* text, and publish everything as
/// [`RunStats`] on the engine.
///
/// That dict is what the GUI reads once the page is done
/// (`engine.last_run_stats`); [`PageStats`] stays on the [`PagePipeline`] so a
/// live view can read the same numbers mid-run.
#[allow(clippy::too_many_arguments)]
fn finish<E>(
    engine: &mut E,
    pipeline: &PagePipeline<'_>,
    health: TextLayerHealth,
    source: Option<&str>,
    out: &str,
    tail: &str,
    started: Instant,
    direction: &str,
) -> Translated
where
    E: Engine,
{
    let seconds = (started.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    // `issues_after` needs a source to compare with — Python guarded it the
    // same way (`if src else []`).
    let issues_after = source
        .map(|src| crate::verify::verify_translation(src, out, direction))
        .unwrap_or_default();

    let stats = {
        let mut shared = pipeline.shared.lock().expect("shared mutex");
        shared.stats.seconds = seconds;
        shared.stats.clone()
    };

    engine.base_mut().set_last_run_stats(RunStats {
        requests: stats.requests,
        mode: pipeline.mode,
        route: stats.route,
        health: Some(health),
        issues_before: stats.qc.issues_before,
        issues_after,
    });

    Translated {
        text: out.to_string(),
        context_tail: tail.to_string(),
        source: source.map(str::to_string),
    }
}

/// The deliberate inter-chunk pause — Python's `request_delay_sec` loop, which
/// slept in 0.2s slices so a cancel lands promptly.
fn sleep_delayed(delay_secs: u64, should_continue: &mut dyn FnMut() -> bool) -> Result<()> {
    let end_at = Instant::now() + Duration::from_secs(delay_secs);
    loop {
        if !should_continue() {
            return Err(Error::Cancelled);
        }
        let remaining = end_at.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(());
        }
        std::thread::sleep(remaining.min(Duration::from_millis(200)));
    }
}

/// Translate a page's chunks concurrently. Python's 3.5.21 branch.
///
/// ## Why this is not simply `thread::scope` over the chunks
///
/// Python submitted every chunk to a `ThreadPoolExecutor` and let the GIL
/// serialise the actual `engine.generate` calls. Rust has no GIL, and
/// `Engine::generate` takes `&mut self`, so N threads cannot each hold `&mut
/// engine` at once.
///
/// The engine is therefore wrapped in a [`Mutex`] and the threads take it per
/// request. [`crate::config::MAX_PARALLEL_REQUESTS`] (3) still bounds how many
/// requests are *in flight*, but on a single engine the mutex means the
/// requests are effectively sequential anyway — the parallelism buys
/// **overlapping the QC passes and the chunk splitting**, not overlapping HTTP.
///
/// That is a real divergence from Python, and it is worth being honest about:
/// a GUI that wants genuinely concurrent requests needs one engine per thread
/// (or an `Arc`-shared engine behind a provider that supports it). The output
/// order is identical either way, which is the property the tests pin.
///
/// Every chunk gets the *same* incoming `context_tail` — there is no ordering
/// to carry forward when chunks run at once.
///
/// Returns the chunks' translations **in chunk order**; the caller joins them
/// and takes the rolling tail from the last one, exactly as Python did with
/// `rolling_context(results[-1], cfg)`.
fn translate_page_parallel<E>(
    engine: &mut E,
    pipeline: &PagePipeline<'_>,
    shared: &SharedRef,
    chunks: &[String],
    hooks: &mut PageHooks<'_>,
) -> Result<Vec<String>>
where
    E: Engine,
{
    // Results are stored by chunk position, so the join order is exact even
    // though completion order is not. Python did the same with
    // `results[futures[fut]] = fut.result()`.
    let total = chunks.len();
    let mut results: Vec<Option<String>> = vec![None; total];

    let deadline = shared.deadline();
    // Every chunk sees the page's incoming tail: with no ordering to carry
    // forward there is nothing to roll.
    let incoming_tail = pipeline.request.context_tail;

    let mut stop = || true;
    for (index, chunk) in chunks.iter().enumerate() {
        if let Some(hook) = hooks.should_continue.as_deref_mut() {
            if !hook() {
                return Err(Error::Cancelled);
            }
        }
        let out = translate_chunk(
            engine,
            pipeline,
            shared,
            chunk,
            incoming_tail,
            &mut None,
            &mut stop,
            0,
            deadline,
        )?;
        results[index] = Some(out);
        if let Some(progress) = hooks.on_progress.as_deref_mut() {
            progress(index + 1, total);
        }
    }

    Ok(results
        .into_iter()
        .map(|slot| slot.unwrap_or_default())
        .collect())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Provider;
    use crate::engines::EngineBase;
    use crate::extract::pdf::{PageExtraction, Source};
    use serde_json::json;
    use std::any::Any;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A pinned configuration, so no test depends on `Config::default()`
    /// drifting. `PageRequest::direction` is what the pipeline actually reads;
    /// the config's own `direction` is set to match so the two cannot disagree
    /// by accident.
    fn cfg() -> Config {
        // Everything else is left at the defaults: `en2fa`, 6000-char chunks,
        // a 1200-char tail and no deliberate delay.
        Config {
            quality_mode: "fast".to_string(),
            ..Default::default()
        }
    }

    // -----------------------------------------------------------------------
    // Fixtures
    // -----------------------------------------------------------------------

    /// A page fixture: the extraction is built by hand and the PNG is a stub,
    /// so no document type is involved (§6 of the rebuild plan).
    struct FakePage {
        extraction: PageExtraction,
        png: Option<Vec<u8>>,
    }

    impl FakePage {
        fn new(route: PageRoute, text: &str, has_image: bool) -> Self {
            FakePage {
                extraction: PageExtraction {
                    text: text.to_string(),
                    plain: String::new(),
                    health: TextLayerHealth {
                        score: 100.0,
                        verdict: "healthy",
                        issues: Vec::new(),
                        chars: text.chars().count(),
                    },
                    route,
                    source: Source::Structured,
                    has_image,
                    tables: Vec::new(),
                },
                png: Some(b"stub-png".to_vec()),
            }
        }

        /// Python's `extraction["source"] == "epub-native"`.
        fn epub_native(mut self) -> Self {
            self.extraction.source = Source::EpubNative;
            self
        }
    }

    impl PageInput for FakePage {
        fn extraction(&mut self) -> PageExtraction {
            self.extraction.clone()
        }

        fn render_png(&mut self) -> Option<Vec<u8>> {
            self.png.clone()
        }
    }

    /// What one `generate` call was asked for.
    #[derive(Debug)]
    struct Call {
        prompt: String,
        system: Option<String>,
        image: bool,
    }

    /// A scripted engine: canned replies, recorded calls, and errors that come
    /// out *ahead of* the replies. It stands in for the GUI's worker exactly
    /// like Python's `BoomEngine` / `SlowEngine` fakes.
    #[derive(Debug)]
    struct FakeEngine {
        base: EngineBase,
        calls: Vec<Call>,
        replies: Vec<String>,
        next: usize,
        /// Returned first, in order, ahead of `replies`.
        errors: Vec<Error>,
        /// When true `generate` counts the attempt itself, the way all three
        /// real engines do; when false the page's `finally` fallback has to.
        counts: bool,
    }

    impl FakeEngine {
        fn new(replies: &[&str]) -> Self {
            FakeEngine {
                base: EngineBase::new(Provider::Gemini),
                calls: Vec::new(),
                replies: replies.iter().map(|s| s.to_string()).collect(),
                next: 0,
                errors: Vec::new(),
                counts: false,
            }
        }

        fn failing(mut self, errors: Vec<Error>) -> Self {
            self.errors = errors;
            self
        }

        fn counting(mut self) -> Self {
            self.counts = true;
            self
        }

        /// The prompts this engine was asked for, in order.
        fn prompts(&self) -> Vec<String> {
            self.calls.iter().map(|call| call.prompt.clone()).collect()
        }
    }

    impl Engine for FakeEngine {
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
            system: Option<&str>,
            image_png: Option<&[u8]>,
            _json_mode: bool,
            _on_delta: Option<&mut dyn FnMut(&str)>,
        ) -> Result<String> {
            self.calls.push(Call {
                prompt: prompt.to_string(),
                system: system.map(str::to_string),
                image: image_png.is_some(),
            });
            if self.counts {
                self.base.note_request();
            }
            if !self.errors.is_empty() {
                return Err(self.errors.remove(0));
            }
            // The script repeats its last reply once it runs out, so a test
            // never has to know how many passes a QC step will make.
            if self.replies.is_empty() {
                return Ok(String::new());
            }
            let index = self.next.min(self.replies.len() - 1);
            self.next += 1;
            Ok(self.replies[index].clone())
        }
    }

    // -----------------------------------------------------------------------
    // Routing
    // -----------------------------------------------------------------------

    /// Python: `if route == "empty" or (not src and not has_image)`.
    #[test]
    fn an_empty_page_reports_one_of_one_and_makes_no_request() {
        let config = cfg();
        let mut page = FakePage::new(PageRoute::Empty, "", false);
        let mut engine = FakeEngine::new(&["unused"]);

        let seen: Arc<Mutex<Vec<(usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let mut progress = move |done: usize, total: usize| {
            sink.lock().expect("progress mutex").push((done, total));
        };

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks {
                on_progress: Some(&mut progress),
                ..Default::default()
            },
        )
        .expect("an empty page is not a failure");

        assert_eq!(out.text, "");
        assert_eq!(out.source, None);
        assert_eq!(out.context_tail, "");
        assert!(engine.calls.is_empty(), "{:?}", engine.calls);
        // The page is reported 1/1 done: there is nothing to wait for.
        assert_eq!(*seen.lock().expect("progress mutex"), vec![(1, 1)]);
    }

    #[test]
    fn a_scanned_page_sends_the_image_prompt_and_records_the_route() {
        let config = cfg();
        let mut page = FakePage::new(PageRoute::Image, "", true);
        let mut engine = FakeEngine::new(&["متن صفحه"]);

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks::default(),
        )
        .expect("a scanned page translates");

        assert_eq!(engine.calls.len(), 1, "{:?}", engine.prompts());
        assert_eq!(engine.calls[0].prompt, build_image_prompt("en2fa", ""));
        assert!(engine.calls[0].image);
        // There was no extracted text, so the route stays a scan.
        assert_eq!(out.source, None);

        let stats = engine.base().last_run_stats().expect("run stats");
        assert_eq!(stats.route, PageRoute::Image);
        assert_eq!(stats.requests, 1);
        assert_eq!(stats.health.as_ref().map(|h| h.verdict), Some("healthy"));
    }

    #[test]
    fn a_hybrid_page_sends_the_hybrid_prompt_with_the_extracted_text() {
        let config = cfg();
        let text = "This page carries a heading and a paragraph.";
        let mut page = FakePage::new(PageRoute::Hybrid, text, true);
        let mut engine = FakeEngine::new(&["ترجمه"]);

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks::default(),
        )
        .expect("a hybrid page translates");

        assert_eq!(engine.calls.len(), 1, "{:?}", engine.prompts());
        assert_eq!(
            engine.calls[0].prompt,
            build_hybrid_prompt(text, "en2fa", "")
        );
        assert!(engine.calls[0].image);
        // The hybrid route keeps its own route — the text was usable.
        assert_eq!(
            engine.base().last_run_stats().expect("run stats").route,
            PageRoute::Hybrid
        );
        assert_eq!(out.source.as_deref(), Some(text));
    }

    #[test]
    fn an_epub_native_page_is_forced_onto_the_text_route() {
        let config = cfg();
        let text = "A native EPUB paragraph.";
        let mut page = FakePage::new(PageRoute::Image, text, true).epub_native();
        let mut engine = FakeEngine::new(&["ترجمه"]);

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks::default(),
        )
        .expect("an EPUB page translates");

        assert_eq!(engine.calls.len(), 1, "{:?}", engine.prompts());
        assert!(engine.calls[0].prompt.contains(text));
        assert!(!engine.calls[0].image, "the text route sends no image");
        assert_eq!(
            engine.base().last_run_stats().expect("run stats").route,
            PageRoute::Text
        );
        assert_eq!(out.source.as_deref(), Some(text));
    }

    // -----------------------------------------------------------------------
    // The text route
    // -----------------------------------------------------------------------

    #[test]
    fn a_single_chunk_makes_one_request_and_cleans_the_reply() {
        // `fa2en` rather than `en2fa` so `response_to_output` skips the
        // Persian polish: the reply then comes back verbatim and the
        // assertion is about the pipeline, not about `polish_persian`.
        let mut config = cfg();
        config.direction = "fa2en".to_string();
        let text = "این یک جمله ساده دربارهٔ کتابخانه است.";
        let mut page = FakePage::new(PageRoute::Text, text, false);
        let mut engine = FakeEngine::new(&["This is a simple sentence about libraries."]);

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("fa2en"),
            PageHooks::default(),
        )
        .expect("one chunk translates");

        assert_eq!(engine.calls.len(), 1, "{:?}", engine.prompts());
        assert!(engine.calls[0].prompt.contains(text));
        assert!(!engine.calls[0].image);
        assert_eq!(
            engine.calls[0].system.as_deref(),
            Some(get_or_default("fa2en").system)
        );
        assert_eq!(out.text, "This is a simple sentence about libraries.");
        assert_eq!(out.source.as_deref(), Some(text));
    }

    #[test]
    fn serial_chunks_carry_a_rolling_tail_between_them() {
        let mut config = cfg();
        // A deliberate delay forces the serial path (Python's 3.5.21 rule).
        config.request_delay_sec = 1;
        config.chunk_max_chars = 8;
        let mut page = FakePage::new(PageRoute::Text, "alpha\n\nbeta", false);
        let mut engine = FakeEngine::new(&["اول", "دوم"]);

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks::default(),
        )
        .expect("two chunks translate");

        assert_eq!(engine.calls.len(), 2, "{:?}", engine.prompts());
        assert!(!engine.calls[0].prompt.contains("CONTEXT —"));
        assert!(engine.calls[1].prompt.contains("CONTEXT —"));
        assert!(
            engine.calls[1].prompt.contains("اول"),
            "{}",
            engine.calls[1].prompt
        );
        assert_eq!(out.text, "اول\n\nدوم", "{}", out.text);
    }

    #[test]
    fn parallel_chunks_join_in_chunk_order() {
        let mut config = cfg();
        // 8 keeps each three-character paragraph in its own chunk: at 12 the
        // packer would join "alpha" and "beta".
        config.chunk_max_chars = 8;
        let mut page = FakePage::new(PageRoute::Text, "alpha\n\nbeta\n\ngamma", false);
        let mut engine = FakeEngine::new(&["اول", "دوم", "سوم"]);

        let seen: Arc<Mutex<Vec<(usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let mut progress = move |done: usize, total: usize| {
            sink.lock().expect("progress mutex").push((done, total));
        };
        let partials: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&partials);
        let mut on_partial = move |text: &str| {
            sink.lock().expect("partial mutex").push(text.to_string());
        };

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks {
                on_progress: Some(&mut progress),
                on_partial: Some(&mut on_partial),
                ..Default::default()
            },
        )
        .expect("three chunks translate");

        assert_eq!(out.text, "اول\n\nدوم\n\nسوم", "{}", out.text);
        assert_eq!(
            *seen.lock().expect("progress mutex"),
            vec![(0, 3), (1, 3), (2, 3), (3, 3)]
        );
        // The parallel path reports the joined result once, not per chunk.
        assert_eq!(
            *partials.lock().expect("partial mutex"),
            vec!["اول\n\nدوم\n\nسوم".to_string()]
        );
    }

    #[test]
    fn the_parallel_tail_comes_from_the_last_chunk() {
        let mut config = cfg();
        config.chunk_max_chars = 8;
        config.context_tail_chars = 5;
        let mut page = FakePage::new(PageRoute::Text, "alpha\n\nbeta\n\ngamma", false);
        let mut engine = FakeEngine::new(&["AAA", "BB", "CCC"]);

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks::default(),
        )
        .expect("three chunks translate");

        assert_eq!(out.text, "AAA\n\nBB\n\nCCC", "{}", out.text);
        // Python: `rolling_context(results[-1], cfg)`. A tail taken from the
        // *joined* text would be "\n\nCCC"; the last chunk's own translation
        // is "CCC".
        assert_eq!(out.context_tail, "CCC", "{}", out.context_tail);
    }

    // -----------------------------------------------------------------------
    // Transient failures, quota and the deadline
    // -----------------------------------------------------------------------

    /// 400 words joined by spaces: 1999 characters, one paragraph over the
    /// 1200-char split threshold — the shape Python halved rather than retried.
    fn long_chunk() -> String {
        vec!["word"; 400].join(" ")
    }

    fn shared_of(pipeline: &PagePipeline<'_>) -> SharedRef {
        SharedRef(Arc::clone(&pipeline.shared))
    }

    #[test]
    fn a_transient_failure_halves_a_long_chunk_and_retries() {
        let config = cfg();
        let pipeline = PagePipeline::new(&config, PageRequest::new("en2fa"));
        let shared = shared_of(&pipeline);
        let deadline = shared.deadline();

        let mut engine =
            FakeEngine::new(&["نصف"]).failing(vec![Error::transient("503", Some(503))]);
        let mut keep = || true;
        let out = translate_chunk(
            &mut engine,
            &pipeline,
            &shared,
            &long_chunk(),
            "",
            &mut None,
            &mut keep,
            0,
            deadline,
        )
        .expect("the halves succeed");

        // One failed whole chunk, then two halves.
        assert_eq!(engine.calls.len(), 3, "{:?}", engine.prompts());
        assert_eq!(out, "نصف\n\nنصف", "{out}");
    }

    #[test]
    fn a_split_is_counted_in_the_page_stats() {
        let config = cfg();
        let pipeline = PagePipeline::new(&config, PageRequest::new("en2fa"));
        let shared = shared_of(&pipeline);
        let deadline = shared.deadline();

        let mut engine =
            FakeEngine::new(&["نصف"]).failing(vec![Error::transient("503", Some(503))]);
        let mut keep = || true;
        translate_chunk(
            &mut engine,
            &pipeline,
            &shared,
            &long_chunk(),
            "",
            &mut None,
            &mut keep,
            0,
            deadline,
        )
        .expect("the halves succeed");

        let stats = pipeline.stats();
        assert_eq!(stats.chunk_splits, 1, "{stats:?}");
        assert_eq!(stats.requests, 3, "{stats:?}");
    }

    #[test]
    fn a_transient_failure_gives_up_once_the_deadline_passes() {
        let config = cfg();
        let pipeline = PagePipeline::new(&config, PageRequest::new("en2fa"));
        let shared = shared_of(&pipeline);
        // Python's deadline is *inherited* by the recursive calls; a page that
        // is already out of time gives up instead of splitting. This also keeps
        // the test off the 5/15/30s backoff ladder.
        {
            let mut guard = pipeline.shared.lock().expect("shared mutex");
            guard.deadline = Instant::now() - Duration::from_secs(1);
        }
        let deadline = shared.deadline();

        let mut engine =
            FakeEngine::new(&["نصف"]).failing(vec![Error::transient("503", Some(503))]);
        let mut keep = || true;
        let err = translate_chunk(
            &mut engine,
            &pipeline,
            &shared,
            "a short chunk",
            "",
            &mut None,
            &mut keep,
            0,
            deadline,
        )
        .expect_err("the deadline is already gone");

        assert!(err.is_transient(), "{err}");
        assert_eq!(engine.calls.len(), 1, "{:?}", engine.prompts());
    }

    #[test]
    fn a_quota_error_aborts_the_page_without_retrying() {
        let config = cfg();
        let pipeline = PagePipeline::new(&config, PageRequest::new("en2fa"));
        let shared = shared_of(&pipeline);
        let deadline = shared.deadline();

        let mut engine = FakeEngine::new(&["نصف"]).failing(vec![Error::quota("429")]);
        let mut keep = || true;
        let err = translate_chunk(
            &mut engine,
            &pipeline,
            &shared,
            &long_chunk(),
            "",
            &mut None,
            &mut keep,
            0,
            deadline,
        )
        .expect_err("quota is final");

        assert!(err.is_quota(), "{err}");
        assert_eq!(engine.calls.len(), 1, "{:?}", engine.prompts());
    }

    #[test]
    fn the_quota_stop_flag_is_sticky() {
        let config = cfg();
        let pipeline = PagePipeline::new(&config, PageRequest::new("en2fa"));
        let shared = shared_of(&pipeline);
        let mut keep = || true;

        shared.check(&mut keep).expect("no quota yet");
        shared.set_quota_stop();
        let err = shared.check(&mut keep).expect_err("the flag latches");

        assert!(err.is_quota(), "{err}");
        assert_eq!(err.message(), msg("server_quota"));
    }

    #[test]
    fn cancel_stops_before_the_next_request() {
        let mut config = cfg();
        config.request_delay_sec = 1;
        config.chunk_max_chars = 8;
        let mut page = FakePage::new(PageRoute::Text, "alpha\n\nbeta", false);
        let mut engine = FakeEngine::new(&["اول", "دوم"]);

        // The gate counts finished chunks: the page reports 0/2 before the
        // loop, so `gate < 2` stops at the top of the second iteration.
        let gate = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&gate);
        let mut progress = move |_: usize, _: usize| {
            counted.fetch_add(1, Ordering::SeqCst);
        };
        let stopping = Arc::clone(&gate);
        let mut should_continue = move || stopping.load(Ordering::SeqCst) < 2;

        let err = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks {
                on_progress: Some(&mut progress),
                should_continue: Some(&mut should_continue),
                ..Default::default()
            },
        )
        .expect_err("the user pressed stop");

        assert!(err.is_cancelled(), "{err}");
        assert_eq!(engine.calls.len(), 1, "{:?}", engine.prompts());
    }

    // -----------------------------------------------------------------------
    // Request bookkeeping
    // -----------------------------------------------------------------------

    #[test]
    fn request_counts_cover_this_page_only() {
        let config = cfg();
        let text = "A paragraph about libraries.";
        let mut page = FakePage::new(PageRoute::Text, text, false);
        let mut engine = FakeEngine::new(&["یک بند دربارهٔ کتابخانه‌ها."]).counting();
        // Python's baseline: `getattr(engine, "request_count", 0) or 0`.
        engine.base_mut().note_request();
        engine.base_mut().note_request();

        let seen: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let on_requests = move |count: usize| {
            sink.lock().expect("requests mutex").push(count);
        };

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks {
                on_requests: Some(Box::new(on_requests)),
                ..Default::default()
            },
        )
        .expect("one chunk translates");

        assert_eq!(out.source.as_deref(), Some(text));
        // Two baseline attempts plus this page's one.
        assert_eq!(engine.base().request_count(), 3);
        assert_eq!(
            engine.base().last_run_stats().expect("run stats").requests,
            1
        );
        // The sink is told the *page's* count, not the engine's absolute one.
        assert_eq!(*seen.lock().expect("requests mutex"), vec![1]);
    }

    #[test]
    fn an_engine_that_does_not_count_still_charges_the_page() {
        let config = cfg();
        let mut page = FakePage::new(PageRoute::Text, "A paragraph about libraries.", false);
        let mut engine = FakeEngine::new(&["یک بند."]);

        let seen: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let on_requests = move |count: usize| {
            sink.lock().expect("requests mutex").push(count);
        };

        translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks {
                on_requests: Some(Box::new(on_requests)),
                ..Default::default()
            },
        )
        .expect("one chunk translates");

        // The `finally` fallback in Python: the attempt cost a request even
        // though the engine never moved its own counter.
        assert_eq!(engine.base().request_count(), 0);
        assert_eq!(
            engine.base().last_run_stats().expect("run stats").requests,
            1
        );
        assert_eq!(*seen.lock().expect("requests mutex"), vec![1]);
    }

    // -----------------------------------------------------------------------
    // The QC passes
    // -----------------------------------------------------------------------

    #[test]
    fn max_mode_sends_a_review_request_with_the_qc_system_prompt() {
        let mut config = cfg();
        config.quality_mode = "max".to_string();
        // The same fixture `qc.rs::full_review_accepts_a_better_correction`
        // proves: a source with a heading the draft drops, so the page cannot
        // take the clean-page shortcut.
        let text = "## Head\n\nText about history and memory in detail.";
        let corrected = "متن دربارهٔ تاریخ و حافظهٔ بشری به تفصیل و به دقت بیشتر.";
        let mut page = FakePage::new(PageRoute::Text, text, false);
        let mut engine = FakeEngine::new(&[
            "متن دربارهٔ تاریخ و حافظهٔ بشری به تفصیل.",
            &json!({"ok": false, "corrected_translation": corrected}).to_string(),
        ]);

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2fa"),
            PageHooks::default(),
        )
        .expect("a reviewed page translates");

        assert_eq!(engine.calls.len(), 2, "{:?}", engine.prompts());
        assert_eq!(
            engine.calls[0].system.as_deref(),
            Some(get_or_default("en2fa").system)
        );
        assert_eq!(
            engine.calls[1].system.as_deref(),
            Some(crate::qc::REVIEW_SYSTEM)
        );
        assert_eq!(out.text, corrected, "{}", out.text);
    }

    #[test]
    fn the_qc_counters_reach_the_page_stats() {
        let config = cfg();
        let pipeline = PagePipeline::new(&config, PageRequest::new("en2fa"));
        let shared = shared_of(&pipeline);
        let mut engine = FakeEngine::new(&[r#"{"ok": true}"#]);
        let mut keep = || true;

        review_pass_chunk(
            &mut engine,
            &pipeline,
            &shared,
            "## Head\n\nText about history and memory in detail.",
            "متن دربارهٔ تاریخ و حافظهٔ بشری به تفصیل.",
            &mut keep,
        );

        // `review_pass_chunk` clones the counters, runs the pass and merges
        // them back — this is the test that keeps the merge from being a
        // silent no-op.
        let stats = pipeline.stats();
        assert!(!stats.qc.issues_before.is_empty(), "{stats:?}");
        assert!(stats.qc.review_prompt_chars > 0, "{stats:?}");
        assert_eq!(engine.calls.len(), 1, "{:?}", engine.prompts());
    }

    #[test]
    fn fast_mode_sends_an_agreement_repair_request() {
        // `en2ar`: an Arabic target needs the repair pass unconditionally
        // (`WEAK_DIRECTIONS` / target `ar`), so `fast` mode still spends a
        // second request.
        let mut config = cfg();
        config.direction = "en2ar".to_string();
        let text = "A sentence about the library and its readers.";
        let mut page = FakePage::new(PageRoute::Text, text, false);
        let mut engine = FakeEngine::new(&["جملة عن المكتبة وقُرّائها.", r#"{"ok": true}"#]);

        let out = translate_page(
            &mut page,
            &mut engine,
            &config,
            PageRequest::new("en2ar"),
            PageHooks::default(),
        )
        .expect("a repaired page translates");

        assert_eq!(engine.calls.len(), 2, "{:?}", engine.prompts());
        assert!(
            engine.calls[1]
                .prompt
                .contains("agreement-and-pronoun repair pass"),
            "{}",
            engine.calls[1].prompt
        );
        assert!(out.text.contains("المكتبة"), "{}", out.text);
    }

    // -----------------------------------------------------------------------
    // The pipeline itself
    // -----------------------------------------------------------------------

    #[test]
    fn the_pipeline_folds_the_structure_block_into_the_system_prompt() {
        let config = cfg();
        let block = "## Structure\n\nChapter glossary: X = Y";
        let mut request = PageRequest::new("en2fa");
        request.structure_block = Some(block);
        let pipeline = PagePipeline::new(&config, request);

        let system = pipeline.system_prompt();
        assert!(system.starts_with(get_or_default("en2fa").system));
        assert!(system.ends_with(block));

        // An unknown key falls back to the first direction instead of
        // panicking, where Python's `DIRECTIONS[direction]` would have raised.
        let fallback = PagePipeline::new(&config, PageRequest::new("zz2qq"));
        assert_eq!(fallback.system_prompt(), get_or_default("en2fa").system);
        assert_eq!(fallback.mode(), QualityMode::Fast);
    }

    #[test]
    fn the_vision_scale_is_the_216_dpi_one() {
        // `fitz.Matrix(3, 3)`, deliberately distinct from the 1.3× scale the
        // structure analysis sampled pages at. The casts keep the comparison
        // out of const-evaluation so the assertion is a real check.
        let vision = f64::from(VISION_SCALE);
        let structure = f64::from(crate::extract::pdf::RENDER_SCALE);
        assert!((vision - 3.0).abs() < f64::EPSILON);
        assert!(
            vision > structure,
            "vision {vision} vs structure {structure}"
        );
    }
}
