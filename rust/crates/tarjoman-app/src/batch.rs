//! Whole-book translation — `BatchWorker` (L2324) and the state the shell
//! keeps around it (M3 slice 4).
//!
//! Python ran this on a `QThread` with nine signals; iced has no thread-affine
//! widgets, so the worker is a plain thread that reports through an unbounded
//! channel ([`BatchEvent`]) while the shell owns the control side
//! (`pause`/`resume`/`cancel` — the three flags `BatchWorker.__init__` kept).
//!
//! ## One page at a time, in order
//!
//! 3.6.18 (the owner's rule, L2471): pages translate one at a time, in order,
//! on every provider. The next page starts only once the current one is
//! translated, **saved** and delivered — `job.set` / `set_context_tail` /
//! `save` run *before* `page_done`, so a drop mid-way leaves the finished page
//! on disk. The rolling context therefore comes from the page before it, never
//! from the start of the run.
//!
//! ## Two documents, two job stores
//!
//! The worker re-opens the PDF and the `JobStore` from their paths, because
//! `mupdf::Document` is not `Send` and `JobStore` is not `Clone` — the same
//! second handle Python held as `view_doc` (see `book.rs`). The shell reloads
//! its own store (`JobStore::load`) whenever the worker reports a page, which
//! is what makes the two agree; nothing is shared between them but the file.
//!
//! ## Known gaps (§9.3)
//!
//! - **No settings update while paused.** Python's `update_settings` (L2372)
//!   marked the config dirty so the next page rebuilt the engine; there is no
//!   settings dialog until slice 5, so the engine is built once per run.
//! - **No `_stop_event`** (3.5.21's quota/parallel stop): it only ever gated
//!   the parallel page path, which 3.6.18 removed.
//! - **The engine is not rebuilt on a settings change mid-run**, so a page that
//!   follows a dialog save still uses the run's original engine. Python marked
//!   the config dirty (`update_settings`, L2372) and the next page rebuilt; the
//!   shell reopens `JobStore` on every page report but not the engine.
//!
//! The location retry *is* here: [`crate::book::location_retry`] wraps each
//! page's `translate_page`, exactly as `_call_with_location_retry` wrapped
//! `_one_page`'s call (L2429).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tarjoman_core::config::{Config, Paths};
use tarjoman_core::engines::{make_engine, Engine};
use tarjoman_core::extract::pdf::PdfDoc;
use tarjoman_core::jobs::JobStore;
use tarjoman_core::qc;
use tarjoman_core::translate::{translate_page, PageHooks, PageRequest, Translated};
use tarjoman_core::Error;

use crate::book::Book;
use crate::dialogs::BatchDialog;
use crate::strings::{num, s, s_fmt};

/// `CONFIG_DEFAULTS["request_delay_sec"]` (L4136) — the dialog's own default,
/// not the stored config's, so the two are spelled out here rather than read
/// off [`Config`].
pub const DEFAULT_DELAY_SEC: u64 = 0;

/// `spin_delay.setRange(0, 30)` (L4135): the largest delay the run accepts.
pub const MAX_DELAY_SEC: u64 = 30;

/// A run the dialog accepted but the shell has not launched yet — the state
/// between `Message::BatchStart` and `Message::BatchCostGo`.
///
/// Python held these five values in locals across the cost question
/// (`start_batch` L5848–5851, answered at L5875); the struct is that span.
/// `restart` has already been applied by the time one exists, because
/// `reset_translations` (L5844) runs *before* the estimate is computed.
#[derive(Debug, Clone)]
pub struct PendingBatch {
    pub start: i64,
    pub end: i64,
    /// `structure_prompt_block(job.structure)`, `None` when the box is off or
    /// the analysis produced nothing.
    pub structure_block: Option<String>,
    pub qc: bool,
    pub delay_sec: u64,
    pub restart: bool,
}

/// The dialog's outcome — `BatchDialog`'s accepted state (L4016), minus the
/// fields the worker never sees.
///
/// `restart` is applied by the shell *before* the worker starts
/// (`start_batch` L5843: `job.reset_translations()`), so it is not part of
/// [`BatchJob`]; it is kept here because the shell needs it to decide whether
/// to clear the saved translations.
#[derive(Debug, Clone)]
pub struct BatchParams {
    /// 0-based, inclusive — `range_0based()` (L4219).
    pub start: i64,
    pub end: i64,
    /// `structure_prompt_block(job.structure)`, `None` when the box is off or
    /// the analysis produced nothing.
    pub structure_block: Option<String>,
    /// `chk_qc` — the fast-mode review pass.
    pub qc: bool,
    /// `spin_delay`, seconds between pages.
    pub delay_sec: u64,
    /// `wants_restart()` (L4202).
    pub restart: bool,
}

/// Everything the batch thread needs, gathered on the main thread.
///
/// `BatchWorker.__init__` (L2335) copied all of these into the thread; the
/// struct is that copy. `Config` is cloned because the worker outlives the
/// update that started it, and `request_delay_sec` is **overwritten** with the
/// dialog's delay exactly as Python did (L2340) — the delay between requests
/// is the run's, not the stored one.
pub struct BatchJob {
    pub path: PathBuf,
    /// Where jobs are written — the shell's `Paths`, so the worker's store is
    /// the same file the shell reloads from.
    pub paths: Paths,
    pub config: Config,
    pub direction: String,
    pub start: i64,
    pub end: i64,
    pub structure_block: Option<String>,
    /// `_rich_context(start)` (L5460): the chapter is looked up *for the page
    /// the run starts on*, not for whichever page happens to be showing.
    pub rich_context: String,
    pub qc: bool,
    pub delay_sec: u64,
    pub source_path: String,
}

impl BatchJob {
    /// Gather a run's request from an open book — the batch counterpart of
    /// [`Book::translate_request`].
    ///
    /// `direction` is the config's own: `launch_batch_worker` (L5933) passes
    /// `self.cfg.get("direction")`, and the shell keeps the two in sync
    /// through `apply_direction`.
    pub fn gather(book: &Book, config: &Config, paths: &Paths, params: &BatchParams) -> Self {
        let mut config = config.clone();
        // L2340: the delay also applies between a page's *chunks*, because it
        // is written into the config the engine reads.
        config.request_delay_sec = params.delay_sec;
        // Read *before* the move below, or the borrow lands after it.
        let direction = config.direction.clone();
        Self {
            path: book.path.clone(),
            paths: paths.clone(),
            config,
            direction,
            start: params.start,
            end: params.end,
            structure_block: params.structure_block.clone(),
            rich_context: book.rich_context_at(params.start.max(0) as usize),
            qc: params.qc,
            delay_sec: params.delay_sec,
            source_path: book.path.to_string_lossy().into_owned(),
        }
    }
}

/// What the worker reports while it runs — `BatchWorker`'s nine signals
/// (L2325–2333).
///
/// `Finished` carries the `finished_batch` message, already localized and
/// already including `wk_remaining`; `Quota` carries `quota_paused`, whose text
/// ends with `wk_quota_suffix`. Both end the run: the shell drops the handles
/// and the controls go dark, which is what lets `on_pause_clicked` (L6045)
/// relaunch the same params from a quota stop.
#[derive(Debug, Clone)]
pub enum BatchEvent {
    /// `page_status` — `lbl_status` text, always page-numbered.
    Status(String),
    /// `page_progress` — `(done, total)` for the whole run. Unlike the
    /// single-page worker, this one *does* emit fractions, so the progress row
    /// can finally show a percentage.
    Progress(usize, usize),
    /// `page_started` — the page about to be translated, for live following.
    PageStarted(i64),
    /// `page_done` — a finished page and its text.
    PageDone(i64, String),
    Paused,
    Resumed,
    /// `quota_paused` — the run stopped on a quota error, with the pages done
    /// so far saved.
    Quota(String),
    /// `finished_batch` — the run ended normally (including "all done").
    Finished(String),
    /// `failed` — a `TranslationError` or anything unexpected.
    Failed(String),
}

type BatchSender = iced::futures::channel::mpsc::UnboundedSender<BatchEvent>;
type BatchReceiver = iced::futures::channel::mpsc::UnboundedReceiver<BatchEvent>;

/// The worker's control handles — the shell's half of `BatchWorker`.
///
/// `_run` / `_paused` / `_cancel` (L2351–2354) are three atomics rather than
/// Python's `threading.Event` plus two bools: `_run` is the "may proceed" flag
/// (`Event.set` ↔ `true`), and the shell reads [`BatchHandles::is_paused`] to
/// label the button. `requests` is the per-page counter `req_count` (L2404) —
/// reset for every page, and read while building the request suffix.
pub struct BatchHandles {
    tx: BatchSender,
    run: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    requests: Arc<Mutex<usize>>,
}

/// Hand-rolled rather than derived: [`BatchState`] is `Debug` and holds an
/// `Arc` of this, and every field is already `Debug` — the derive would only
/// add a name for the struct it is on.
impl std::fmt::Debug for BatchHandles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchHandles")
            .field("paused", &self.is_paused())
            .field("cancelled", &self.is_cancelled())
            .field("requests", &self.request_count())
            .finish_non_exhaustive()
    }
}

/// A cheap clone of the handle set: one sender clone and four `Arc` bumps.
///
/// The owned `PageHooks::on_requests` slot has to be `'static`, so a page's
/// counter closure cannot borrow the shell's handles — it takes its own copy
/// of them instead ([`one_page`]).
impl Clone for BatchHandles {
    fn clone(&self) -> Self {
        BatchHandles {
            tx: self.tx.clone(),
            run: Arc::clone(&self.run),
            paused: Arc::clone(&self.paused),
            cancel: Arc::clone(&self.cancel),
            requests: Arc::clone(&self.requests),
        }
    }
}

impl BatchHandles {
    /// A handle set wired to a fresh channel; the receiver half is what the
    /// shell feeds to `Task::run(rx, Message::BatchEvent)`.
    pub fn channel() -> (BatchHandles, BatchReceiver) {
        let (tx, rx) = iced::futures::channel::mpsc::unbounded();
        (
            BatchHandles {
                tx,
                // `_run` starts *set* (L2352): a run that is not paused.
                run: Arc::new(AtomicBool::new(true)),
                paused: Arc::new(AtomicBool::new(false)),
                cancel: Arc::new(AtomicBool::new(false)),
                requests: Arc::new(Mutex::new(0)),
            },
            rx,
        )
    }

    /// `is_paused()` (L2359) — the pause button's label follows it.
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    /// `pause()` (L2362): stop proceeding, and say so. The worker is inside
    /// [`waiting`] at this point and parks there; the `Paused` event lands on
    /// the shell's queue and is handled on the next update, which is the one
    /// frame of lag a channel costs over Qt's direct signal.
    pub fn pause(&self) {
        self.run.store(false, Ordering::Relaxed);
        self.paused.store(true, Ordering::Relaxed);
        self.send(BatchEvent::Paused);
    }

    /// `resume()` (L2367).
    pub fn resume(&self) {
        self.paused.store(false, Ordering::Relaxed);
        self.run.store(true, Ordering::Relaxed);
        self.send(BatchEvent::Resumed);
    }

    /// `cancel()` (L2378): stop for good. `_run` is set so a parked worker
    /// wakes up, and [`waiting`] then reports the cancel.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.run.store(true, Ordering::Relaxed);
    }

    /// Whether [`BatchHandles::cancel`] has been called — `btn_cancel_batch`
    /// greys out from here (L6062), since a second click is inert.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// `req_count`'s current value — the ` — N requests` suffix.
    pub fn request_count(&self) -> usize {
        *self.requests.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Reset the per-page counter — `_one_page` (L2404) starts a fresh one for
    /// every page.
    pub fn reset_requests(&self) {
        *self.requests.lock().unwrap_or_else(|e| e.into_inner()) = 0;
    }

    /// Note a request count and report it — `on_requests` (L2415).
    pub fn note_requests(&self, page: i64, count: usize) {
        *self.requests.lock().unwrap_or_else(|e| e.into_inner()) = count;
        self.send(BatchEvent::Status(
            s_fmt("wk_page_working", &[("p", &num(page + 1))]) + &req_suffix(count),
        ));
    }

    /// Hand one event to the shell. A dropped receiver (the window closed
    /// mid-run) is not an error worth reporting.
    pub fn send(&self, event: BatchEvent) {
        let _ = self.tx.unbounded_send(event);
    }
}

/// ` — N requests`, empty while the count is 0 — `req_suffix` (L2407).
fn req_suffix(count: usize) -> String {
    if count == 0 {
        String::new()
    } else {
        format!(" — {}", s_fmt("wk_requests", &[("n", &num(count))]))
    }
}

/// `_continue()` (L2382): block while paused, and stop on cancel.
///
/// The 0.1s poll is Python's; it is what keeps a paused run responsive to a
/// cancel without a condition variable.
fn waiting(handles: &BatchHandles) -> bool {
    while !handles.run.load(Ordering::Relaxed) {
        if handles.cancel.load(Ordering::Relaxed) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    !handles.cancel.load(Ordering::Relaxed)
}

/// `_sleep(seconds)` (L2390) — the delay between pages, interruptible by both
/// pause and cancel. `false` means the run was cancelled inside the sleep.
fn pause_sleep(handles: &BatchHandles, seconds: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < deadline {
        if !waiting(handles) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    true
}

/// How a run ended — the three terminal signals of `run()` (L2511–2518).
enum BatchEnd {
    /// `finished_batch`. Includes the cancel case: Python raised
    /// `CancelledError` and its handler emitted `wk_cancelled`, which is a
    /// *finished* message, not a failure.
    Finished(String),
    /// `quota_paused`.
    Quota(String),
    /// `failed`.
    Failed(String),
}

/// `run()` (L2460): translate the missing pages of `[start, end]`, in order.
///
/// Every report goes through [`BatchHandles`]; the terminal event is sent by
/// the caller ([`batch_translation`]) so that the worker's sender is dropped
/// *after* it, which is what ends the shell's stream.
fn run_batch(job: &BatchJob, handles: &BatchHandles) -> BatchEnd {
    let mut done = 0usize;

    // The worker's own handles: `mupdf::Document` is not `Send`, and the job
    // store is keyed on the same path the shell reloads from.
    let doc = match PdfDoc::open(&job.path) {
        Ok(doc) => doc,
        Err(err) => return BatchEnd::Failed(failure_message(&err)),
    };
    let mut store = JobStore::open(&job.path, &job.paths);
    if store.switch_direction(&job.direction) {
        let _ = store.save();
    }

    let todo = store.missing_pages(job.start, job.end);
    let total_todo = todo.len();
    if total_todo == 0 {
        return BatchEnd::Finished(s("wk_all_done"));
    }
    let mut context = store.context_tail();
    handles.send(BatchEvent::Progress(0, total_todo));

    // One engine for the whole run (3.6.18): the fallback model, the retry
    // state and the connection are all per-run, and rebuilding it per page
    // would throw the keep-alive away.
    let mut engine = match make_engine(&job.config, None) {
        Ok(engine) => engine,
        Err(err) => return BatchEnd::Failed(failure_message(&err)),
    };

    for &page in &todo {
        if !waiting(handles) {
            return BatchEnd::Finished(cancelled_message(done));
        }
        match one_page(
            page,
            &doc,
            &mut store,
            &mut engine,
            job,
            &mut context,
            handles,
        ) {
            Ok(()) => {}
            Err(err) => {
                // A cancel inside the page is the same ending as a cancel
                // between pages; everything else is a failure or a quota stop.
                if err.is_cancelled() {
                    return BatchEnd::Finished(cancelled_message(done));
                }
                if err.is_quota() {
                    return BatchEnd::Quota(quota_message(&err));
                }
                return BatchEnd::Failed(failure_message(&err));
            }
        }
        done += 1;
        handles.send(BatchEvent::Progress(done, total_todo));
        if job.delay_sec > 0 && !pause_sleep(handles, job.delay_sec) {
            return BatchEnd::Finished(cancelled_message(done));
        }
    }

    let remaining = store.missing_pages(job.start, job.end).len();
    let mut message = s_fmt("wk_done", &[("n", &num(done))]);
    if remaining > 0 {
        message.push_str(&s_fmt("wk_remaining", &[("n", &num(remaining))]));
    }
    BatchEnd::Finished(message)
}

/// `_one_page` (L2389): translate one page, store it, and report it.
///
/// The four `PageHooks` are Python's `on_prog` / `on_partial` / `on_requests` /
/// `_page_continue`, each closing over the page number so the status lines read
/// "Page N — …". `should_continue` is `_page_continue` (L2397) — `_continue()`
/// *and* the stop event; the second half has nothing left to gate (§9.3), so
/// it is [`waiting`].
fn one_page(
    page: i64,
    doc: &PdfDoc,
    store: &mut JobStore,
    engine: &mut Box<dyn Engine>,
    job: &BatchJob,
    context: &mut String,
    handles: &BatchHandles,
) -> Result<(), Error> {
    let mut pdf_page = doc.page(page as usize)?;
    handles.send(BatchEvent::PageStarted(page));
    handles.reset_requests();

    // Every closure borrows `handles` rather than cloning its halves: the
    // handles are shared (`&`), the hooks only ever `&mut` the closures
    // themselves, and `BatchHandles` is `Send + Sync` because all of its state
    // is behind atomics and an `Arc<Mutex<_>>`.
    let mut on_progress = move |done: usize, total: usize| {
        let count = handles.request_count();
        let base = if total > 1 {
            s_fmt(
                "wk_page_chunk",
                &[("p", &num(page + 1)), ("i", &num(done)), ("n", &num(total))],
            )
        } else {
            // `wk_page_chunk` with one chunk would read "chunk 1 of 1"; Python
            // used the plain "working" line instead (L2411 vs L2415).
            s_fmt("wk_page_working", &[("p", &num(page + 1))])
        };
        handles.send(BatchEvent::Status(base + &req_suffix(count)));
    };

    // `streamed_chars` is per page (L2421): the count restarts for every page.
    let streamed = Arc::new(Mutex::new(0usize));
    let mut on_partial = {
        let streamed = streamed.clone();
        move |text: &str| {
            let count = {
                let mut counter = streamed.lock().unwrap_or_else(|e| e.into_inner());
                *counter += text.chars().count();
                *counter
            };
            handles.send(BatchEvent::Status(
                s_fmt(
                    "wk_page_streaming",
                    &[("p", &num(page + 1)), ("n", &num(count))],
                ) + &req_suffix(handles.request_count()),
            ));
        }
    };

    let mut should_continue = move || waiting(handles);

    // The request and the hooks are rebuilt per attempt because
    // `translate_page` *moves* both, and [`location_retry`] may call this action
    // a second time. Python's `lambda eng:` (L2429) did the same on every
    // iteration of its retry loop. The three borrowed closures above stay put —
    // `BatchHandles` is shared behind atomics, so a retry reuses them with the
    // request counter and the streamed-character count intact.
    //
    // `on_requests` is the exception: `PageHooks::on_requests` is an owned
    // `Box<dyn FnMut>`, so building it once outside and boxing it would move it
    // on the first attempt and leave nothing to box on the retry. It takes its
    // own handle clone per attempt instead — `BatchHandles` is `Clone` and
    // `Send`, and the clone points at the same atomics.
    // The call is in a block so `context`'s borrow ends here: it is a
    // `&mut String`, and the `*context = context_tail` further down needs the
    // slot free. `context` is *reborrowed* rather than moved into the closure —
    // a `move` would take the `&mut` itself and leave nothing to write through.
    let action_result = {
        let context = &*context;
        let mut action = move |engine: &mut Box<dyn Engine>| {
            let request = PageRequest {
                direction: &job.direction,
                structure_block: job.structure_block.as_deref(),
                rich_context: &job.rich_context,
                context_tail: context,
                source_path: Some(job.source_path.as_str()),
            };
            let owned_handles = handles.clone();
            let on_requests = move |count: usize| owned_handles.note_requests(page, count);
            let hooks = PageHooks {
                on_progress: Some(&mut on_progress),
                on_partial: Some(&mut on_partial),
                should_continue: Some(&mut should_continue),
                on_requests: Some(Box::new(on_requests)),
            };
            translate_page(&mut pdf_page, engine, &job.config, request, hooks)
        };
        crate::book::location_retry(&job.config, engine, &mut action)
    };

    let Translated {
        text,
        context_tail,
        source,
    } = action_result?;

    // 3.5.0: a fallback model is never silent — the notice is shown right
    // there, before the QC pass can overwrite the status line (L2446).
    let notice = engine.base_mut().pop_fallback_notice();
    if !notice.is_empty() {
        handles.send(BatchEvent::Status(format!("⚠️ {notice}")));
    }

    // The QC pass runs **only** in fast mode: maximum mode already reviewed
    // inside `translate_page`, and a third request would cost more than it
    // saves (L2449).
    let mut text = text;
    if job.qc && source.is_some() && quality_is_fast(&job.config) {
        if !waiting(handles) {
            return Err(Error::Cancelled);
        }
        handles.send(BatchEvent::Status(s_fmt("wk_qc", &[("p", &num(page + 1))])));
        let source_text = source.unwrap_or_default();
        // `review_translation` takes a *closure*, not the engine: it supplies
        // `QC_SYSTEM` itself (L4625) and drives the engine through the same
        // request path. The block scopes the borrow, so the next page can use
        // the engine mutably.
        let reviewed = {
            let mut generate = |prompt: &str, system: &str| {
                engine.generate(prompt, Some(system), None, false, None)
            };
            qc::review_translation(&mut generate, &source_text, &text, &job.direction)
        };
        text = reviewed;
    }

    // Saved *before* delivery (L2493): if the run drops on the next page, this
    // page is still on disk.
    store.set(page, &text);
    *context = context_tail;
    store.set_context_tail(context);
    let _ = store.save();

    handles.send(BatchEvent::PageDone(page, text));
    Ok(())
}

/// `quality_mode_of(self.cfg) == "fast"` (L2452).
fn quality_is_fast(config: &Config) -> bool {
    // `verify::QualityMode` is private; `tarjoman_core::QualityMode` is the
    // re-exported one, which is what the match names.
    matches!(
        tarjoman_core::verify::quality_mode_of(Some(&config.quality_mode)),
        tarjoman_core::QualityMode::Fast
    )
}

/// `wk_cancelled` with the count translated (L2512).
fn cancelled_message(done: usize) -> String {
    s_fmt("wk_cancelled", &[("n", &num(done))])
}

/// `f"{exc}" + S("wk_quota_suffix")` (L2514).
fn quota_message(err: &Error) -> String {
    format!("{}{}", err.message(), s("wk_quota_suffix"))
}

/// `str(exc)` for a `TranslationError`, `S("unexpected", detail=…)` for
/// anything else (L2516–2518).
///
/// The split is by variant: `Message`/`Transient` are the ported
/// `TranslationError`s and `Cancelled` never reaches here, so there is no
/// "unexpected" wrapper left to apply — the message is already localized.
fn failure_message(err: &Error) -> String {
    err.message().to_string()
}

/// Translate a whole book on a worker thread.
///
/// The thread owns the [`Arc`] clone and drops it when it returns, which closes
/// the channel *after* the terminal event has been queued — the same ordering
/// rule as `book::page_translation`'s `Done`.
pub fn batch_translation(job: BatchJob, handles: Arc<BatchHandles>) {
    let end = run_batch(&job, &handles);
    match end {
        BatchEnd::Finished(message) => handles.send(BatchEvent::Finished(message)),
        BatchEnd::Quota(message) => handles.send(BatchEvent::Quota(message)),
        BatchEnd::Failed(message) => handles.send(BatchEvent::Failed(message)),
    }
}

/// Everything the shell knows about a whole-book run, and about the dialog
/// that starts one.
///
/// Python spread this across `self.batch_worker`, `self.batch_params`,
/// `self._batch_started_pages`, `self._batch_done_pages` and
/// `self._following_batch`; the grouping is the one the shell needs. The
/// three that decide what the view draws are [`BatchState::controls_visible`]
/// (the pause/cancel buttons), [`BatchState::progress`] (the determinate bar)
/// and [`BatchState::dialog`] (the modal).
///
/// A quota stop keeps [`BatchState::params`] and drops the handles, mirroring
/// `_cleanup_batch` (L5964): the buttons stay up and relaunch the same run,
/// which is what `on_pause_clicked` (L6053) does.
#[derive(Debug, Default)]
pub struct BatchState {
    /// The running worker's control handles. `None` once the run ended.
    pub handles: Option<Arc<BatchHandles>>,
    /// The parameters the run was launched with — kept past its end so the
    /// same run can be relaunched from a quota stop.
    pub params: Option<BatchParams>,
    /// `on_batch_paused` (L6008): mirrors [`BatchHandles::is_paused`], and is
    /// what relabels the button.
    pub paused: bool,
    /// `_following_batch` (L5961): live-follow the page being translated,
    /// until the user turns a page themselves (L5630).
    pub following: bool,
    /// `_batch_started_pages` (L5959).
    pub started: Vec<i64>,
    /// `_batch_done_pages` (L5960).
    pub done: Vec<i64>,
    /// `on_progress` (L5775)'s `(done, total)` — the last fraction the
    /// worker reported, which is what makes the progress row determinate.
    pub progress: Option<(usize, usize)>,
    /// The open dialog, i.e. the modal is up.
    pub dialog: Option<BatchDialog>,
    /// A run the dialog accepted, waiting on the cost question.
    pub pending: Option<PendingBatch>,
    /// The rendered `anthropic_cost_body` — `None` when no prompt is owed.
    pub cost: Option<String>,
}

impl BatchState {
    /// `btn_pause`'s label — `resume_btn` while paused (L6009) or stopped on a
    /// quota (L6020), `pause` otherwise.
    pub fn pause_label(&self) -> String {
        if self.paused {
            s("resume_btn")
        } else {
            s("pause")
        }
    }

    /// `_set_batch_controls(active)` (L5716): both buttons are shown and live
    /// only while a run is up — or while a finished run's params are still
    /// held, which is the quota case (`on_pause_clicked` relaunches them).
    pub fn controls_visible(&self) -> bool {
        self.handles.is_some() || self.params.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config for the state helpers, in the app's default direction.
    fn config() -> Config {
        Config {
            direction: "en2fa".to_string(),
            ..Config::default()
        }
    }

    /// `pause` / `resume` / `cancel` are the three flags, and the events they
    /// emit are what the shell labels the button from.
    #[test]
    fn the_controls_flip_the_run_flag_and_report_themselves() {
        let (handles, mut rx) = BatchHandles::channel();
        assert!(!handles.is_paused(), "a fresh run is not paused");
        assert!(handles.run.load(Ordering::Relaxed), "_run starts set");

        handles.pause();
        assert!(handles.is_paused());
        assert!(!handles.run.load(Ordering::Relaxed), "pause() clears _run");
        assert!(matches!(rx.try_recv(), Ok(BatchEvent::Paused)));

        handles.resume();
        assert!(!handles.is_paused());
        assert!(handles.run.load(Ordering::Relaxed));
        assert!(matches!(rx.try_recv(), Ok(BatchEvent::Resumed)));

        // `cancel()` sets `_run` so a parked worker wakes, then reports the
        // cancel through `waiting`.
        handles.cancel();
        assert!(handles.run.load(Ordering::Relaxed));
        assert!(!waiting(&handles), "a cancelled run never proceeds");
        assert!(rx.try_recv().is_err(), "no more events");
    }

    /// `_continue` (L2382) parks while paused and stops on cancel — the whole
    /// pause/cancel contract.
    #[test]
    fn waiting_parks_while_paused_and_stops_on_cancel() {
        let (handles, _rx) = BatchHandles::channel();
        assert!(waiting(&handles), "a running worker proceeds");

        // Cancel while parked: `waiting` must return false rather than hang on
        // the pause. Same thread, so the store is visible at once.
        handles.pause();
        handles.cancel();
        assert!(!waiting(&handles));

        // …and a cancel before the run starts stops it too.
        let (handles, _rx) = BatchHandles::channel();
        handles.cancel();
        assert!(!waiting(&handles));
    }

    /// `_sleep` (L2390) is interruptible: a zero-second delay returns at once,
    /// and a cancelled sleep reports the cancel without waiting it out.
    #[test]
    fn the_inter_page_sleep_is_interruptible() {
        let (handles, _rx) = BatchHandles::channel();
        assert!(pause_sleep(&handles, 0));

        handles.cancel();
        assert!(
            !pause_sleep(&handles, 30),
            "a cancelled sleep does not wait"
        );
    }

    /// The per-page request counter is reset for every page and read back by
    /// the suffix builder — `req_count` (L2404) and `req_suffix` (L2407).
    #[test]
    fn the_request_suffix_is_empty_until_a_request_lands() {
        let (handles, mut rx) = BatchHandles::channel();
        assert_eq!(req_suffix(0), "");
        assert_eq!(handles.request_count(), 0);

        handles.note_requests(4, 3);
        assert_eq!(handles.request_count(), 3);
        assert_eq!(
            req_suffix(3),
            format!(" — {}", s_fmt("wk_requests", &[("n", &num(3))]))
        );

        handles.reset_requests();
        assert_eq!(handles.request_count(), 0);
        // …and `note_requests` reported the page-numbered status line.
        assert!(matches!(rx.try_recv(), Ok(BatchEvent::Status(_))));
    }

    /// `quality_is_fast` (L2452) — the QC pass is gated on the config's mode,
    /// and an unrecognised value falls back to maximum, so no QC pass.
    #[test]
    fn the_qc_pass_is_gated_on_fast_quality() {
        assert!(quality_is_fast(&Config {
            quality_mode: "fast".to_string(),
            ..config()
        }));
        assert!(!quality_is_fast(&config()), "the default is maximum");
        assert!(!quality_is_fast(&Config {
            quality_mode: String::new(),
            ..config()
        }));
    }

    /// The terminal messages carry their counts through the localized table —
    /// `wk_cancelled` (L2512) and the `wk_quota_suffix` append (L2514).
    #[test]
    fn the_terminal_messages_carry_their_counts() {
        assert_eq!(
            cancelled_message(2),
            s_fmt("wk_cancelled", &[("n", &num(2))])
        );
        let err = Error::quota("429");
        assert_eq!(quota_message(&err), format!("429{}", s("wk_quota_suffix")));
        // A generic failure is the message itself (`str(exc)`, L2516).
        assert_eq!(failure_message(&Error::msg("boom")), "boom");
    }

    /// `is_cancelled` is what greys the cancel button out (L6062), and it is
    /// false until `cancel()` is called — a pause is not a cancel.
    #[test]
    fn a_pause_is_not_a_cancel() {
        let (handles, _rx) = BatchHandles::channel();
        assert!(!handles.is_cancelled());

        handles.pause();
        assert!(!handles.is_cancelled(), "pausing keeps the run");

        handles.cancel();
        assert!(handles.is_cancelled());
    }

    /// `controls_visible` (L5716) and `pause_label` (L6009): the buttons are
    /// up for a running run *and* for a quota stop, whose params are kept so
    /// the same run can be relaunched.
    #[test]
    fn the_controls_follow_the_run_and_its_params() {
        let state = BatchState::default();
        assert!(!state.controls_visible(), "nothing running");
        assert_eq!(state.pause_label(), s("pause"));

        let (handles, _rx) = BatchHandles::channel();
        let mut running = BatchState {
            handles: Some(Arc::new(handles)),
            ..BatchState::default()
        };
        assert!(running.controls_visible());

        // Paused, or stopped on a quota: the button offers to resume.
        running.paused = true;
        assert_eq!(running.pause_label(), s("resume_btn"));
        running.paused = false;
        running.params = Some(BatchParams {
            start: 0,
            end: 1,
            structure_block: None,
            qc: false,
            delay_sec: 0,
            restart: false,
        });
        assert!(running.controls_visible(), "a quota stop keeps them up");
    }

    /// `BatchJob::gather` copies what the thread needs and **overwrites** the
    /// config's delay with the run's (L2340), the way Python did.
    #[test]
    fn a_run_carries_its_own_delay_into_the_config_it_clones() {
        let dir = std::env::temp_dir().join(format!("tarjoman-app-batch-{}", std::process::id()));
        let path = crate::book::sample_book(&dir, "batch.pdf", 2);
        let paths = Paths::from_base(dir.clone());
        let mut config = config();
        config.request_delay_sec = 7;
        let book = match Book::open(&path, &config, &paths) {
            crate::book::Opened::Book(book) => *book,
            crate::book::Opened::Failed(message) => panic!("{message}"),
        };

        let params = BatchParams {
            start: 0,
            end: 1,
            structure_block: Some("structure".to_string()),
            qc: true,
            delay_sec: MAX_DELAY_SEC,
            restart: false,
        };
        let job = BatchJob::gather(&book, &config, &paths, &params);

        assert_eq!(job.config.request_delay_sec, MAX_DELAY_SEC);
        assert_eq!(job.delay_sec, MAX_DELAY_SEC);
        assert_eq!(job.start, 0);
        assert_eq!(job.end, 1);
        assert!(job.qc);
        assert_eq!(job.structure_block.as_deref(), Some("structure"));
        assert_eq!(job.direction, "en2fa");
        assert_eq!(job.source_path, path.to_string_lossy());
        // The config the shell holds is untouched — the worker owns its copy.
        assert_eq!(config.request_delay_sec, 7);
    }
}
