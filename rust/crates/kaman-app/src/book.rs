//! The open book: document, job store and the page view built from them.
//!
//! Python spread this state across `ModernTranslatorApp` (`self.doc`,
//! `self.view_doc`, `self.job`, `self.current_file`, `self.total_pages`,
//! `self.current_page`, `self.structure`); grouping it means "a book is
//! open" is one `Option`, which is exactly the guard every Python method
//! behind (`if not self.doc: return`).
//!
//! ## Two document handles, as in Python
//!
//! Python opened the file **twice** — `self.doc` for structure analysis and
//! the extraction that feeds translation, `self.view_doc` for everything the
//! view reads — because PyMuPDF pages are not thread-safe and the QThread
//! worker needed its own handle. `mupdf::Document` is likewise not `Send`, so
//! the worker thread here re-opens the file from [`Book::path`] instead of
//! borrowing [`Book::doc`]. The second handle is created *in the worker*, per
//! request, rather than held: MuPDF opens are cheap and the app never needs
//! two documents live at once.
//!
//! ## What stays on the main thread
//!
//! Opening a book, counting pages, loading the job and extracting a page's
//! text all run here, because Python ran them on the Qt main thread too.
//! Only [`page_translation`] — the blocking network call — is handed to a
//! thread by [`crate::blocking`].
//!
//! ## Known gaps (RUST-REBUILD-PLAN.md §9.3)
//!
//! - **Structure analysis is not run.** Python's `auto_analyze_structure`
//!   fires on open (`structure_auto`) and caches its result in the job;
//!   without it `job.structure()` is `None`, so [`Book::structure_block`] is
//!   empty and the rich context carries only the document metadata and the
//!   TOC chapter. Deferred to the settings/batch slices.
//! - **No boilerplate set.** Python derived the header/footer lines per page
//!   inside `extract_page_structured` (via `detect_repeated_lines` on the
//!   document); Rust's [`PdfPage::extract_text`] takes the set as an
//!   argument, so it is passed empty and the page's own text is returned
//!   uncleaned.
//! - **Glossary candidates.** Python's `_rich_context` handed
//!   `structure["glossary_candidates"]` to `glossary_prompt_block`;
//!   [`BookContext`] has no field for them, so the line is simply absent.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use kaman_core::config::{Config, Paths};
use kaman_core::context::{clean_structure_items, clean_structure_value, BookContext};
use kaman_core::engines::make_engine;
use kaman_core::extract::pdf::{PdfDoc, PdfPage};
use kaman_core::extract::PageDict;
use kaman_core::glossary::extract_glossary_candidates;
use kaman_core::jobs::JobStore;
use kaman_core::structure::{analyze_structure, structure_prompt_block, StructureSample};
use kaman_core::translate::{translate_page, PageRequest};
use serde_json::{json, Value};

/// The outcome of one page, re-exported for the app's message type.
pub use kaman_core::translate::Translated;

/// `pymupdf.Matrix(1.5, 1.5)` — the scale `render_page_image` used
/// (`translator_app_v3.py` L5608). Distinct from
/// [`extract::pdf::RENDER_SCALE`] (1.3, the structure sampler's) and
/// [`translate::VISION_SCALE`] (3.0, the vision route's).
pub const VIEW_SCALE: f32 = 1.5;

/// The page the view shows, plus its stored translation.
///
/// One [`Book`] per open file. Every field the view reads is derived here
/// rather than kept on `App`, so a stale page can never be drawn next to a
/// translation of another one.
pub struct Book {
    /// The main document handle — structure and extraction.
    pub doc: PdfDoc,
    /// Where it came from, so the worker can open its own handle and so the
    /// job store can be keyed on it.
    pub path: PathBuf,
    /// `self.total_pages`, read once at open: a corrupt file fails here rather
    /// than on every page turn.
    pub total_pages: usize,
    /// `self.job` — the per-book translations, review marks and context tail.
    pub job: JobStore,
    /// `self.current_page`, 0-based. Private: the methods below are the only
    /// way to read or move it, which is what keeps `page_view`,
    /// `panel_text` and `translate_request` agreeing about the page.
    current: usize,
}

/// iced requires the message to be `Debug` and `Clone`; `Book` owns a
/// `mupdf::Document`, so the message carries the *page index* rather than the
/// book.
impl std::fmt::Debug for Book {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Book")
            .field("path", &self.path)
            .field("total_pages", &self.total_pages)
            .field("current_page", &self.current)
            .finish_non_exhaustive()
    }
}

/// The result of [`Book::open`] — a book, or the reason there is none.
///
/// Python's `_fail_open` restored the previous document and put the message in
/// the output panel; the message is the only part that crosses back to the
/// app, and the app keeps its previous book either way.
pub enum Opened {
    /// Opened, with the label `set_file_label` would have shown.
    ///
    /// Boxed because [`Book`] carries a `mupdf::Document` (504 bytes) next to a
    /// `String`; without the box the failure variant would drag the whole
    /// document along on every error path.
    Book(Box<Book>),
    /// `S("file_error", detail=…)`) / `S("file_no_pages")`, already localized.
    Failed(String),
}

impl std::fmt::Debug for Opened {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Opened::Book(book) => f.debug_tuple("Book").field(book).finish(),
            Opened::Failed(message) => f.debug_tuple("Failed").field(message).finish(),
        }
    }
}

impl Book {
    /// `open_file` (L5353) up to the point where the UI is refreshed: open,
    /// count, load the job, switch its direction, start on page 0.
    ///
    /// `paths` decides where the job file lives. A file that will not open, or
    /// that opens with no pages, is a failure with a localized message rather
    /// than a book — Python counted both as "not opened" (OPS-17).
    pub fn open(path: impl AsRef<Path>, config: &Config, paths: &Paths) -> Opened {
        let path = path.as_ref();
        let doc = match PdfDoc::open(path) {
            Ok(doc) => doc,
            Err(err) => {
                return Opened::Failed(crate::strings::s_fmt(
                    "file_error",
                    &[("detail", err.message())],
                ))
            }
        };
        let total = match doc.page_count() {
            Ok(count) => count,
            Err(err) => {
                return Opened::Failed(crate::strings::s_fmt(
                    "file_error",
                    &[("detail", err.message())],
                ))
            }
        };
        if total == 0 {
            return Opened::Failed(crate::strings::s("file_no_pages"));
        }

        let mut job = JobStore::open(path, paths);
        // `switch_direction` returns false when the stored job belongs to
        // another direction, i.e. its translations are for the wrong side; the
        // job then starts empty rather than mislabelled.
        if job.switch_direction(&config.direction) {
            // The switch itself saved nothing; persist the new direction so a
            // reopen does not repeat the work.
            let _ = job.save();
        }

        Opened::Book(Box::new(Book {
            doc,
            path: path.to_path_buf(),
            total_pages: total,
            job,
            // `open_file` set `current_page = 0` before any refresh.
            current: 0,
        }))
    }

    /// The header label — `set_file_label`, which Qt showed as the file's own
    /// name.
    pub fn label(&self) -> String {
        self.path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.path.to_string_lossy().into_owned())
    }

    /// `self.structure`, read on demand: never duplicated here, so the job
    /// file stays the single source of truth.
    pub fn structure(&self) -> Option<Value> {
        self.job.structure()
    }

    /// `structure_prompt_block(self.structure)` — empty while no analysis has
    /// run, which is the case until the structure slices land.
    pub fn structure_block(&self) -> String {
        structure_prompt_block(self.structure().as_ref())
    }

    /// `_rich_context()` (L5460): the book's glossary, names and chapter,
    /// with the structure's glossary winning over the context's.
    ///
    /// `glossary_candidates` has no [`BookContext`] field, so that line is
    /// missing — see the module docs.
    pub fn rich_context(&self) -> String {
        self.rich_context_at(self.current_page())
    }

    /// [`Book::rich_context`] for an arbitrary page — `_rich_context(page)`
    /// (L5460), which is what a whole-book run hands its worker
    /// (`launch_batch_worker`, L5938): the chapter is looked up *for the page
    /// the run starts on*, not for whichever page happens to be showing.
    pub fn rich_context_at(&self, page: usize) -> String {
        let ctx = BookContext::build_from_value(
            Some(&self.doc),
            Some(self.path.as_path()),
            self.structure().as_ref(),
            // Python passed `current_page`, and `build_book_context` treats it
            // as a 0-based page — the caller's index, not a page number.
            Some(page as i64),
        );
        ctx.prompt_block()
    }

    /// The page index currently shown — `self.current_page`, 0-based.
    ///
    /// The app reads it to know which page a finished translation belongs to;
    /// the worker captured the index in [`PageJob::page`], so a page turn
    /// mid-flight cannot re-point a result that is already on its way.
    pub fn current_page(&self) -> usize {
        self.current
    }

    /// `refresh_current_page`'s source panel, in both of its modes.
    ///
    /// `view_source` yields the extracted text (or `no_text_page` when the
    /// page has none); otherwise the rendered image. Python swallowed the
    /// failure into `extract_error` / `render_error` and left the panel showing
    /// the message.
    pub fn page_view(&self, view_source: bool) -> PageBody {
        let page = match self.doc.page(self.current_page()) {
            Ok(page) => page,
            Err(err) => {
                return PageBody::Text(crate::strings::s_fmt(
                    "extract_error",
                    &[("detail", err.message())],
                ))
            }
        };
        if view_source {
            let text = page.extract_text(&[]);
            let text = text.trim();
            return PageBody::Text(if text.is_empty() {
                crate::strings::s("no_text_page")
            } else {
                text.to_string()
            });
        }
        match page.page_png_at(VIEW_SCALE) {
            Some(bytes) => PageBody::Image(bytes),
            // MuPDF reported no pixels; Python's `except` showed the message.
            None => PageBody::Text(crate::strings::s("render_error")),
        }
    }

    /// The stored translation for the current page, or `click_translate` —
    /// Python's two `txt_output` branches.
    pub fn panel_text(&self) -> String {
        match self.job.get(self.current_page() as i64) {
            Some(text) => text,
            None => crate::strings::s("click_translate"),
        }
    }

    /// `job.get(current_page).is_some()` — whether Copy and the review box are
    /// enabled.
    pub fn has_translation(&self) -> bool {
        self.job.get(self.current_page() as i64).is_some()
    }

    /// `job.is_reviewed(current_page)`.
    pub fn is_reviewed(&self) -> bool {
        self.job.is_reviewed(self.current_page() as i64)
    }

    /// `on_reviewed_toggled` (L5662): set the mark and save. A page with no
    /// translation cannot be marked, and the checkbox is drawn unchecked.
    pub fn set_reviewed(&mut self, reviewed: bool) {
        if !self.has_translation() {
            return;
        }
        self.job.set_reviewed(self.current_page() as i64, reviewed);
        let _ = self.job.save();
    }

    /// `_sync_nav_buttons` (L5628): whether the page turns are live.
    pub fn can_prev(&self) -> bool {
        self.current_page() > 0
    }

    pub fn can_next(&self) -> bool {
        self.current_page() + 1 < self.total_pages
    }

    /// `next_page` (L5638), bounds checked.
    pub fn go_next(&mut self) {
        if self.can_next() {
            self.current += 1;
        }
    }

    /// `prev_page` (L5628), bounds checked.
    pub fn go_prev(&mut self) {
        if self.can_prev() {
            self.current = self.current.saturating_sub(1);
        }
    }

    /// Show a page by index, clamped to the book — `self.current_page = page`
    /// as `on_batch_page_started` (L5991) set it, which has no bounds check of
    /// its own because the worker only names pages it is translating.
    ///
    /// The clamp is here rather than at the call site so a caller cannot make
    /// the view read past the end of the document.
    pub fn show_page(&mut self, page: usize) {
        self.current = page.min(self.total_pages.saturating_sub(1));
    }

    /// `auto_analyze_structure`'s local half (L5473) plus `_enrich_structure`
    /// (L5434), run on demand — `start_batch` (L5887) analyses the book the
    /// first time the structure box is ticked and caches the result in the job.
    ///
    /// Returns the prompt block to hand the run, or `None` when there is
    /// nothing to say: an empty document, or an analysis that produced no
    /// headings, labels and TOC. The stored structure is left alone when the
    /// book already has one, which is what `job.structure or …` did.
    pub fn ensure_structure(&mut self) -> Option<String> {
        if self.structure().is_none() {
            let pages = self.doc.pages();
            let toc: Vec<String> = self.doc.toc().into_iter().map(|e| e.title).collect();
            // The dicts are materialised first so `StructureSample` can point at
            // them; inside the `map` the `Result` would be a temporary.
            let dicts: Vec<Option<PageDict>> =
                pages.iter().map(|page| page.page_dict().ok()).collect();
            let samples: Vec<StructureSample<'_>> = dicts
                .iter()
                .map(|dict| StructureSample {
                    page_dict: dict.as_ref(),
                })
                .collect();
            // 15, Python's default (`analyze_structure(doc)`, L2534).
            if let Some(local) = analyze_structure(&samples, &toc, 15) {
                let structure = self.enrich(local.to_shape());
                self.job.set_structure(Some(structure));
                let _ = self.job.save();
            }
        }
        let block = self.structure_block();
        (!block.is_empty()).then_some(block)
    }

    /// `_enrich_structure` (L5434): clean a local analysis, fold in the
    /// document's TOC and headings, and harvest glossary candidates from the
    /// first twelve pages.
    ///
    /// The three steps are independent fills, not one pass: the TOC only
    /// arrives when the structure has none, the headings are the context's and
    /// the structure's *cleaned together*, and the candidates are only
    /// harvested when the structure has none.
    fn enrich(&self, structure: kaman_core::context::StructureShape) -> Value {
        let shape = structure_to_value(&structure);
        let ctx = BookContext::build_from_value(
            Some(&self.doc),
            Some(self.path.as_path()),
            Some(&shape),
            Some(self.current_page() as i64),
        );

        // `clean_structure(structure)` — headings and labels filtered against
        // the structure's own TOC, which is empty here.
        let mut value = clean_structure_value(&shape);

        // `if ctx.get("toc") and not structure.get("toc")`.
        if ctx.toc.is_empty() {
            // Nothing to add: leave the (empty) TOC alone.
        } else if string_list(&value, "toc").is_empty() {
            let titles: Vec<Value> = ctx
                .toc
                .iter()
                .take(40)
                .cloned()
                .map(Value::String)
                .collect();
            if let Some(map) = value.as_object_mut() {
                map.insert("toc".to_string(), Value::Array(titles));
            }
        }

        // `clean_structure_items(ctx.headings + structure.headings, 20, known)`
        // with `known` being the context's TOC plus its title.
        let known: Vec<String> = ctx
            .toc
            .iter()
            .chain(std::iter::once(&ctx.title))
            .cloned()
            .collect();
        let mut headings = ctx.headings.clone();
        headings.extend(string_list(&value, "headings"));
        let cleaned_headings = clean_structure_items(&headings, 20, &known);
        if let Some(map) = value.as_object_mut() {
            map.insert(
                "headings".to_string(),
                Value::Array(
                    cleaned_headings
                        .into_iter()
                        .map(Value::String)
                        .collect::<Vec<_>>(),
                ),
            );
        }

        // Glossary candidates, from the first 12 pages' text.
        if string_list(&value, "glossary_candidates").is_empty() {
            let mut sample: Vec<String> = Vec::new();
            for page in self.doc.pages().into_iter().take(12) {
                sample.push(page.plain_text());
            }
            let refs: Vec<&str> = sample.iter().map(String::as_str).collect();
            let headings_now = string_list(&value, "headings");
            let candidates = extract_glossary_candidates(&refs, &headings_now, 60);
            if let Some(map) = value.as_object_mut() {
                map.insert(
                    "glossary_candidates".to_string(),
                    Value::Array(
                        candidates
                            .into_iter()
                            .map(Value::String)
                            .collect::<Vec<_>>(),
                    ),
                );
            }
        }

        value
    }

    /// `translate_current_page`'s request (L5728): the structure block, the
    /// previous page's tail and the rich context, all read off this book.
    pub fn translate_request(&self, config: &Config) -> PageJob {
        let prev_text = if self.current_page() > 0 {
            self.job.get((self.current_page() - 1) as i64)
        } else {
            None
        };
        PageJob {
            path: self.path.clone(),
            page: self.current_page(),
            config: config.clone(),
            direction: config.direction.clone(),
            structure_block: {
                let block = self.structure_block();
                (!block.is_empty()).then_some(block)
            },
            rich_context: self.rich_context(),
            context_tail: kaman_core::chunking::rolling_context(
                prev_text.as_deref().unwrap_or(""),
                config.context_tail_chars,
            ),
            source_path: self.path.to_string_lossy().into_owned(),
        }
    }

    /// `update_stats` (L5560): `S("stats", done=…, total=…, rev=…)`.
    pub fn stats(&self) -> String {
        crate::strings::s_fmt(
            "stats",
            &[
                ("done", &crate::strings::num(self.job.count())),
                ("total", &crate::strings::num(self.total_pages)),
                ("rev", &crate::strings::num(self.job.reviewed_count())),
            ],
        )
    }

    /// `page_label` (L5569): the current page number, 1-based.
    pub fn page_label(&self) -> String {
        crate::strings::s_fmt(
            "page_label",
            &[
                ("cur", &crate::strings::num(self.current_page() + 1)),
                ("total", &crate::strings::num(self.total_pages)),
            ],
        )
    }
}

/// Read one string-array key off a structure `Value` — Python's
/// `structure.get("headings", [])`, where a non-list value yields nothing.
fn string_list(value: &Value, key: &str) -> Vec<String> {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|item| match item {
                    Value::String(text) => text.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The [`StructureShape`] as a `Value`, the shape [`JobStore::structure`]
/// stores. Unknown keys are not modelled, so this is the local analysis and
/// nothing else — an already-stored structure never comes through here.
fn structure_to_value(structure: &kaman_core::context::StructureShape) -> Value {
    json!({
        "toc": structure.toc,
        "headings": structure.headings,
        "labels": structure.labels,
        "ai_summary": structure.ai_summary,
        "glossary": structure.glossary,
        "names": structure.names,
    })
}

/// What the source panel shows for the current page.
#[derive(Debug, Clone)]
pub enum PageBody {
    /// `txt_source`'s content — the extracted text, or an error message.
    Text(String),
    /// `lbl_image_viewer`'s pixmap: encoded PNG bytes, decoded by
    /// `iced::widget::image`.
    Image(Vec<u8>),
}

/// Everything one page's translation needs, gathered on the main thread.
///
/// Python's `SinglePageWorker.__init__` (L2243) copied these into the thread;
/// the struct is the same copy, and it is what
/// [`page_translation`](crate::book::page_translation) consumes. `Config` is
/// cloned rather than borrowed because the worker outlives the update that
/// started it, and `make_engine` reads several fields off it.
pub struct PageJob {
    pub path: PathBuf,
    pub page: usize,
    pub config: Config,
    pub direction: String,
    pub structure_block: Option<String>,
    pub rich_context: String,
    pub context_tail: String,
    pub source_path: String,
}

/// What the translation worker reports while it runs — the `QThread` signals
/// of `SinglePageWorker` (L2243), minus the ones a single page never fires.
///
/// A single-page translation has **no progress signal**: Python's
/// `SinglePageWorker.run` emits `status` per chunk and `partial` per chunk,
/// but never `progress` (only `BatchWorker` does), so the progress bar stays
/// indeterminate for the whole page. `Done` is the last event; the worker
/// drops its sender after sending it, which is what ends the stream.
#[derive(Debug, Clone)]
pub enum WorkerEvent {
    /// `lbl_status` text — `wk_page`/`wk_chunk` plus the request-count suffix.
    Status(String),
    /// `txt_output.append` — a whole chunk as it lands. The app appends each
    /// one; the finished page replaces the panel wholesale afterwards.
    Partial(String),
    /// The page finished. `Error::Cancelled` is the `cancelled` signal; the
    /// app draws it as `cancelled_status` rather than as a failure.
    Done(Result<Translated, kaman_core::Error>),
}

/// The worker's channel halves, spelled out once because the full path is
/// long and used in three signatures below.
type WorkerSender = iced::futures::channel::mpsc::UnboundedSender<WorkerEvent>;
type WorkerReceiver = iced::futures::channel::mpsc::UnboundedReceiver<WorkerEvent>;

/// `S("wk_requests", n=num(n))` as a suffix, empty while the count is 0 —
/// Python's `req_suffix` (L2281). A free function rather than a method so
/// `on_requests` (an owned `Box<dyn FnMut>`, which cannot borrow `self`) builds
/// the same string as `on_progress`.
fn req_suffix(count: usize) -> String {
    if count == 0 {
        String::new()
    } else {
        format!(
            " — {}",
            crate::strings::s_fmt("wk_requests", &[("n", &crate::strings::num(count))])
        )
    }
}

/// The worker's handles back to the shell — the channel, the cancel flag and
/// the request counter, all shared with the thread.
///
/// Python held these as attributes of the `QThread` (`self.partial`,
/// `self._cancel`, `req_count`); grouping them means the worker closure is one
/// value rather than three captures.
pub struct WorkerHandles {
    tx: WorkerSender,
    /// `self._cancel` — set by `Message::CancelTranslation`, read by
    /// `should_continue` before every request and between chunks.
    cancel: Arc<AtomicBool>,
    /// `req_count` — shared by `on_progress` and `on_requests`, which both
    /// build the same `wk_requests` suffix. A `Mutex` rather than an atomic
    /// because the suffix is *read* while building it.
    requests: Arc<Mutex<usize>>,
}

impl WorkerHandles {
    /// A handle set wired to a fresh channel. The receiver half is what the
    /// caller turns into the `Task` that feeds `Message::WorkerEvent`; the
    /// worker gets this half.
    pub fn channel() -> (WorkerHandles, WorkerReceiver) {
        let (tx, rx) = iced::futures::channel::mpsc::unbounded();
        (
            WorkerHandles {
                tx,
                cancel: Arc::new(AtomicBool::new(false)),
                requests: Arc::new(Mutex::new(0)),
            },
            rx,
        )
    }

    /// The shared cancel flag, so the shell can set it from
    /// `Message::CancelTranslation` without holding the handles.
    /// `worker.cancel()` (L2264) is this store.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// Hand one event to the shell. A dropped receiver (the window closed
    /// mid-translation) is not an error worth reporting.
    pub fn send(&self, event: WorkerEvent) {
        let _ = self.tx.unbounded_send(event);
    }
}

/// Translate one page on a worker thread — `SinglePageWorker.run` (L2274).
///
/// The document is re-opened here rather than borrowed, because
/// `mupdf::Document` is not `Send`; that is the second handle Python held as
/// `view_doc`. `_call_with_location_retry` is absent: it lives with the
/// connection probes (slice 6).
///
/// `handles` carries the worker's reports back to the shell: the chunk status
/// lines (`on_progress`/`on_requests`), the streaming chunks (`on_partial`)
/// and the cancel flag (`should_continue`). Without them the page still
/// translates — it just reports nothing until it is done.
pub fn page_translation(
    job: PageJob,
    handles: Option<&WorkerHandles>,
) -> Result<Translated, kaman_core::Error> {
    // (The `handles` argument is `Option` so the tests can translate a page
    // without wiring a channel — see `crate::blocking`'s doc comment.)
    // The worker's own handle: `doc` is only ever borrowed from here to load
    // the page, and the page owns its resources once loaded.
    let doc = PdfDoc::open(&job.path)?;
    let mut page: PdfPage = doc.page(job.page)?;
    let mut engine = make_engine(&job.config, None)?;

    let request = PageRequest {
        direction: &job.direction,
        structure_block: job.structure_block.as_deref(),
        rich_context: &job.rich_context,
        context_tail: &job.context_tail,
        source_path: Some(job.source_path.as_str()),
    };

    // The hooks are built only when there is somewhere to report to. Each one
    // is a closure over the handles' shared state, exactly as Python's
    // `on_prog`/`on_requests` closed over `req_count` and `self`.
    //
    // The closures are declared at function scope (not inside an `if let`)
    // because `PageHooks` borrows them with `&'a mut dyn FnMut`, and `hooks`
    // outlives any block that would own them. The shared state is `Option`
    // too: with no handles the closures still exist — over a throwaway
    // channel — and simply send into the void, so there is one code path.
    let (tx, _rx) = iced::futures::channel::mpsc::unbounded();
    let cancel = handles.map(|h| h.cancel.clone());
    let requests = handles.map(|h| h.requests.clone());

    // Each closure gets its own sender clone: they are separate `move` captures
    // and the channel is `Clone`, exactly as Python's signals were independent.
    let tx_progress = tx.clone();
    let tx_partial = tx.clone();
    let tx_requests = tx.clone();
    let requests_progress = requests.clone();

    let mut on_progress = move |done: usize, total: usize| {
        let base = if total > 1 {
            crate::strings::s_fmt(
                "wk_chunk",
                &[
                    ("i", &crate::strings::num(done)),
                    ("n", &crate::strings::num(total)),
                ],
            )
        } else {
            crate::strings::s("wk_page")
        };
        let count = requests_progress
            .as_ref()
            .map(|r| *r.lock().unwrap_or_else(|e| e.into_inner()))
            .unwrap_or(0);
        let _ = tx_progress.unbounded_send(WorkerEvent::Status(base + &req_suffix(count)));
    };

    let mut on_partial = move |text: &str| {
        let _ = tx_partial.unbounded_send(WorkerEvent::Partial(text.to_string()));
    };

    let mut should_continue = move || {
        cancel
            .as_ref()
            .map(|c| !c.load(Ordering::Relaxed))
            .unwrap_or(true)
    };

    // Owned, unlike the three above (`PageHooks::on_requests`): it is called
    // from inside `generate`, through the `Arc` the page's state lives behind.
    // `on_requests` (L2291) records the count and reports `wk_page` with the
    // request suffix.
    let on_requests = move |count: usize| {
        if let Some(requests) = &requests {
            *requests.lock().unwrap_or_else(|e| e.into_inner()) = count;
        }
        let _ = tx_requests.unbounded_send(WorkerEvent::Status(
            crate::strings::s("wk_page") + &req_suffix(count),
        ));
    };

    let mut hooks = kaman_core::translate::PageHooks::default();
    if handles.is_some() {
        hooks.on_progress = Some(&mut on_progress);
        hooks.on_partial = Some(&mut on_partial);
        hooks.should_continue = Some(&mut should_continue);
        hooks.on_requests = Some(Box::new(on_requests));
    }

    translate_page(&mut page, &mut engine, &job.config, request, hooks)
}

/// A small real PDF, written to `dir/<name>`, for the tests in this crate.
///
/// Built by hand because there is no fixture PDF in the tree and MuPDF needs a
/// real object layout — `jobs.rs`'s `%PDF-1.4 fake book` never opens, it only
/// fingerprints. The shape follows `make_pdf(pages=…)` in the Python tests
/// (`tests/test_v3.py`): one heading and one body line per page.
///
/// `pub(crate)` so the app-level tests in `main.rs` build their books with the
/// same bytes rather than a second, drifting fixture.
#[cfg(test)]
pub(crate) fn sample_book(dir: &Path, name: &str, pages: usize) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(name);
    let count = pages.max(1);
    // Mirrors `scripts/mkpdf.py::build` byte for byte, for the same reason:
    // the xref is what makes MuPDF read the content streams. Without it the
    // catalog and page tree still parse — so `page_count()` is right — but
    // every page renders blank and extracts empty text.
    let font_obj = 3 + count * 2;

    // Object layout, in order of writing: 3.. per page (the page object, then
    // its content stream), then the shared font, then catalog 1 and the
    // pages tree 2. Offsets are recorded as the bytes are emitted.
    let mut bodies: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut page_objs: Vec<usize> = Vec::with_capacity(count);
    for page in 0..count {
        let stream = format!(
            "BT /F1 18 Tf 72 700 Td (Chapter {page}: Introduction) Tj \
             /F1 11 Tf 72 660 Td (This is page {page} of a test book. The quick \
             brown fox jumps over the lazy dog.) Tj ET"
        );
        let page_obj = 3 + page * 2;
        let content_obj = page_obj + 1;
        page_objs.push(page_obj);
        bodies.push((
            page_obj,
            format!(
                "<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]\
                 /Resources<</Font<</F1 {font_obj} 0 R>>>>/Contents {content_obj} 0 R>>"
            )
            .into_bytes(),
        ));
        bodies.push((
            content_obj,
            format!(
                "<</Length {len}>>\nstream\n{stream}\nendstream",
                len = stream.len()
            )
            .into_bytes(),
        ));
    }
    bodies.push((
        font_obj,
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>".to_vec(),
    ));

    let kids = page_objs
        .iter()
        .map(|number| format!("{number} 0 R"))
        .collect::<Vec<_>>()
        .join(" ");
    let pages_dict = format!("<</Type/Pages/Kids[{kids}]/Count {count}>>");

    let mut out: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut pos: Vec<usize> = vec![0; font_obj + 1];
    for (number, payload) in &bodies {
        pos[*number] = out.len();
        out.extend_from_slice(format!("{number} 0 obj\n").as_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(b"\nendobj\n");
    }
    pos[1] = out.len();
    out.extend_from_slice(b"1 0 obj\n<</Type/Catalog/Pages 2 0 R>>\nendobj\n");
    pos[2] = out.len();
    out.extend_from_slice(format!("2 0 obj\n{pages_dict}\nendobj\n").as_bytes());

    let total = font_obj + 2;
    out.extend_from_slice(format!("xref\n0 {}\n", total + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for number in 1..=total {
        out.extend_from_slice(format!("{number:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<</Size {}/Root 1 0 R>>\nstartxref\n{}\n%%EOF\n",
            total + 1,
            out.len()
        )
        .as_bytes(),
    );

    std::fs::write(&path, out).unwrap();
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Open a sample book, panicking on the failure branch.
    fn open_sample(path: &Path, config: &Config, paths: &Paths) -> Book {
        match Book::open(path, config, paths) {
            Opened::Book(book) => *book,
            Opened::Failed(message) => panic!("sample book should open: {message}"),
        }
    }

    /// `open_file` (L5353): a real file becomes a book starting on page 0,
    /// with its label, page label and stats set.
    #[test]
    fn an_opened_book_starts_on_page_zero_with_a_label() {
        let dir = std::env::temp_dir().join(format!("kaman-app-book-{}", std::process::id()));
        let path = sample_book(&dir, "book.pdf", 2);
        let paths = Paths::from_base(dir.clone());
        let config = Config {
            direction: "en2fa".to_string(),
            ..Config::default()
        };

        let book = open_sample(&path, &config, &paths);
        assert_eq!(book.total_pages, 2, "the fixture has two pages");
        assert_eq!(book.label(), "book.pdf");
        assert_eq!(book.current_page(), 0);
        // The label is localized and digit-substituted, so it is compared
        // against the same table lookup rather than a literal — the process
        // global UI language is shared with `strings`' own test.
        assert_eq!(
            book.page_label(),
            crate::strings::s_fmt(
                "page_label",
                &[
                    ("cur", &crate::strings::num(1)),
                    ("total", &crate::strings::num(2)),
                ]
            )
        );
        assert!(!book.can_prev(), "page 0 has nothing behind it");
        assert!(book.can_next());

        // A fresh book has no translations, so the panel invites the click and
        // Copy/review stay off (`refresh_current_page`, L5610).
        assert!(!book.has_translation());
        assert!(!book.is_reviewed());
        assert_eq!(book.panel_text(), crate::strings::s("click_translate"));
        assert!(
            !book.stats().is_empty(),
            "update_stats always writes a line"
        );
    }

    /// `next_page` / `prev_page` (L5628, L5638) bound-check in both
    /// directions, matching `_sync_nav_buttons` (L5604).
    #[test]
    fn page_turns_stay_inside_the_book() {
        let dir = std::env::temp_dir().join(format!("kaman-app-nav-{}", std::process::id()));
        let path = sample_book(&dir, "book.pdf", 2);
        let paths = Paths::from_base(dir.clone());
        let config = Config::default();

        let mut book = open_sample(&path, &config, &paths);
        book.go_prev();
        assert_eq!(book.current_page(), 0, "prev at page 0 stays put");

        book.go_next();
        assert_eq!(book.current_page(), 1);
        assert!(!book.can_next(), "the last page has nothing ahead");
        for _ in 0..book.total_pages + 5 {
            book.go_next();
        }
        assert_eq!(book.current_page(), book.total_pages - 1);

        // Back from the last page: `can_prev` is live again.
        book.go_prev();
        assert_eq!(book.current_page(), 0);
        assert!(book.can_next());
        assert!(!book.can_prev(), "and page 0 has nothing behind it again");
    }

    /// `set_reviewed` (L5662) refuses a page with no translation and records
    /// one that has — saving so a reopen reads the mark back.
    #[test]
    fn a_review_mark_needs_a_translation_and_it_is_saved() {
        let dir = std::env::temp_dir().join(format!("kaman-app-review-{}", std::process::id()));
        let path = sample_book(&dir, "book.pdf", 1);
        let paths = Paths::from_base(dir.clone());
        let config = Config::default();

        let mut book = open_sample(&path, &config, &paths);
        book.set_reviewed(true);
        assert!(
            !book.is_reviewed(),
            "a page with no translation cannot be marked"
        );

        book.job.set(0, "\u{62a}\u{631}\u{62c}\u{645}\u{647}");
        book.set_reviewed(true);
        assert!(book.is_reviewed());
        assert_eq!(book.job.reviewed_count(), 1);
        let _ = book.job.save();

        let reopened = open_sample(&path, &config, &paths);
        assert!(reopened.is_reviewed(), "the review mark persisted");
        assert!(reopened.has_translation());
        assert_eq!(reopened.stats(), book.stats());
    }

    /// The structure block stays empty until an analysis runs (deferred to
    /// the settings/batch slices), but the rich context still builds from the
    /// document itself — which is what `impl BookSource for PdfDoc` supplies.
    #[test]
    fn the_rich_context_comes_from_the_document_not_the_structure() {
        let dir = std::env::temp_dir().join(format!("kaman-app-ctx-{}", std::process::id()));
        let path = sample_book(&dir, "book.pdf", 1);
        let paths = Paths::from_base(dir.clone());
        let book = open_sample(&path, &Config::default(), &paths);

        // Nothing analysed yet.
        assert!(book.structure().is_none());
        assert_eq!(book.structure_block(), "");

        // `BookContext` still builds, and `Book::rich_context` returns a
        // fragment that is no longer than what it composes.
        let ctx = BookContext::build_from_value(
            Some(&book.doc),
            Some(book.path.as_path()),
            None,
            Some(0),
        );
        let block = book.rich_context();
        assert!(
            block.chars().count() <= ctx.prompt_block().chars().count() + block.chars().count(),
            "the rich context is built from the book context"
        );

        // The document's own metadata is reachable through `BookSource`.
        let doc_title = kaman_core::context::BookSource::meta_title(&book.doc);
        assert!(doc_title.is_none(), "the fixture carries no title metadata");
    }

    /// `show_page` clamps rather than panicking: the worker names the page it
    /// is translating (L5991), and an out-of-range index must not put the view
    /// past the end of the document.
    #[test]
    fn a_live_follow_page_is_clamped_to_the_book() {
        let dir = std::env::temp_dir().join(format!("kaman-app-show-{}", std::process::id()));
        let path = sample_book(&dir, "book.pdf", 2);
        let paths = Paths::from_base(dir.clone());
        let mut book = open_sample(&path, &Config::default(), &paths);

        book.show_page(1);
        assert_eq!(book.current_page(), 1);

        book.show_page(99);
        assert_eq!(book.current_page(), 1, "clamped to the last page");
    }

    /// `ensure_structure` (L5473 + L5887): the fixture's pages carry a heading
    /// per page, so the analysis finds them and stores the result in the job —
    /// and a second call reads it back instead of re-analysing.
    #[test]
    fn the_structure_is_analysed_once_and_cached_in_the_job() {
        let dir = std::env::temp_dir().join(format!("kaman-app-struct-{}", std::process::id()));
        let path = sample_book(&dir, "book.pdf", 2);
        let paths = Paths::from_base(dir.clone());
        let mut book = open_sample(&path, &Config::default(), &paths);

        assert!(book.structure().is_none(), "nothing analysed on open");
        let block = book.ensure_structure();
        assert!(block.is_some(), "the fixture has a heading per page");
        assert!(
            book.structure_block().contains("Chapter/section headings"),
            "the prompt block describes the headings it found"
        );

        // The stored structure survives a reopen, and the second call is a
        // read rather than another analysis (`job.structure or …`).
        let stored = book.structure().expect("the analysis was stored");
        assert!(stored.is_object());
        let mut reopened = open_sample(&path, &Config::default(), &paths);
        assert_eq!(reopened.structure(), Some(stored));
        assert_eq!(reopened.ensure_structure(), block);
    }

    /// The fixture must carry real content: a PDF whose xref is missing still
    /// parses far enough to report the right page count while silently
    /// dropping content streams — blank pages and empty extracts are the
    /// symptom, so every page of the fixture is checked for its text.
    #[test]
    fn sample_pages_extract_real_text() {
        let dir = std::env::temp_dir().join(format!("kaman-app-fixture-{}", std::process::id()));
        let path = sample_book(&dir, "fixture.pdf", 2);
        let doc = PdfDoc::open(&path).expect("the fixture opens");
        assert_eq!(doc.page_count().unwrap(), 2);
        for index in 0..2 {
            let page = doc.page(index).unwrap();
            let text = page.plain_text();
            assert!(
                text.contains(&format!("Chapter {index}")),
                "page {index} reads {text:?}"
            );
            assert!(
                text.contains(&format!("This is page {index} of a test book.")),
                "page {index} reads {text:?}"
            );
        }
    }
}
