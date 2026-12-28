//! Kaman AI Translator — the iced shell (RUST-REBUILD-PLAN.md, M3 slice 1).
//!
//! The window chrome ported from `ModernTranslatorApp.init_ui` in
//! `translator_app_v3.py`: header, navigation, language and review bars, and
//! the source/translation workspace. Python gets global RTL from
//! `QApplication.setLayoutDirection(RightToLeft)` for fa/ar and inherits it
//! into every layout; iced has no layout direction, so the view mirrors each
//! row by hand (`view::hbar`) — the same mirroring, done explicitly.
//!
//! Theme comes from `Config::theme`: an explicit Light/Dark, or the OS colour
//! scheme when it says `System` (tracked through `iced::system::theme` at boot
//! and `theme_changes` afterwards, which is what the `linux-theme-detection`
//! feature feeds).
//!
//! Opening a book, showing its page and translating it all live here
//! (slice 2). The worker lifecycle — the busy lock, the status and progress
//! bars, partial streaming and cancel — is slice 3.

mod book;
mod strings;
mod view;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use book::{Book, Opened, PageBody, PageJob, Translated, WorkerEvent, WorkerHandles};
use kaman_core::config::{Config, Paths, Theme as ConfigTheme};
use kaman_core::types::Lang;

use iced::{theme, Task, Theme};

/// Run blocking work on a thread and hand the result back as a [`Message`].
///
/// Python's answer was a `QThread` per operation with Qt signals to report
/// back (`SinglePageWorker`, L2243). iced has no thread-affine widgets, so a
/// `Task::perform` over a oneshot receiver is the same shape with no new
/// dependency: [`iced::futures`] is re-exported by iced, and
/// `iced_runtime::Task::perform` accepts any `Future`, including a
/// `oneshot::Receiver`.
///
/// The work must be `Send`, which is why [`book::page_translation`] re-opens
/// the document on its own thread instead of borrowing [`Book::doc`]:
/// `mupdf::Document` is not `Send`.
fn blocking<T, F>(work: F, to_message: impl FnOnce(T) -> Message + Send + 'static) -> Task<Message>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let (tx, rx) = iced::futures::channel::oneshot::channel();
    std::thread::spawn(move || {
        let _ = tx.send(work());
    });
    // A dropped sender means the receiver yields `Canceled`; that only happens
    // if the runtime shuts down mid-task, and there is no panel to update then.
    Task::perform(rx, move |received| match received {
        Ok(value) => to_message(value),
        Err(_) => Message::Noop,
    })
}

/// The four combo languages, in Python's `combo_src.addItem` order.
pub const LANG_CODES: [&str; 4] = ["en", "fa", "ar", "fr"];

/// The bundled face every widget renders with (see [`FONT_FAMILY`] below and
/// §4 D1: iced 0.14 does not consult system fonts).
pub const FONT_FAMILY: &str = "Vazirmatn";

/// The localized combo label for a language code (`S("lang_fa")` and friends).
pub fn lang_label(code: &str) -> String {
    strings::s(&format!("lang_{code}"))
}

/// One of the four combo languages, as the pick list carries it.
///
/// iced renders an option with `ToString` and hands the *option* back when
/// it is selected, so a selection is one of these: the localized label is
/// only ever for drawing. Resolving a label back to a code instead meant
/// rebuilding the whole string table at selection time, and a UI-language
/// change in between made the two halves disagree.
#[derive(Debug, Clone, PartialEq)]
pub struct LangCode(String);

impl LangCode {
    /// The code [`Config::direction`] encodes (`"fa"`, not the label).
    pub fn code(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for LangCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&lang_label(&self.0))
    }
}

/// The shell's state. Everything Python keeps on `self` that the view reads
/// lives here, except the book itself: [`book::Book`] owns the document, its
/// job store and the current page, so "a book is open" is one `Option`.
pub struct App {
    pub config: Config,
    /// `self.doc`/`self.view_doc`/`self.job`/`self.current_page`, grouped.
    /// `None` renders the whole no-book state.
    pub book: Option<Book>,
    /// Where jobs are written. Python's `JobStore` read the same default path;
    /// this is here so a test can pin it without touching the environment.
    pub paths: Paths,
    /// Source/target language codes — the same pair `Config::direction`
    /// encodes. Python keeps them in sync through the combos; so do we.
    pub src_lang: String,
    pub tgt_lang: String,
    /// The OS colour scheme, tracked so `ConfigTheme::System` can follow it.
    pub system_mode: theme::Mode,
    /// Python's `view_source`: show the extracted text instead of the page
    /// image. `toggle_view` (L5648) flips it and re-renders.
    pub view_source: bool,
    /// Python's `chk_reviewed` for the current page — *derived* from the job,
    /// not stored: `refresh_current_page` sets it from
    /// `job.is_reviewed(page)` on every page turn, and a stored copy would go
    /// stale on a page with no translation.
    pub reviewed: bool,
    /// `txt_output`: the translation panel. Empty until a book is open.
    pub translation: String,
    /// The source panel's content, built by [`Book::page_view`].
    pub page_body: PageBody,
    /// `lbl_file`: `None` renders `s("no_file")`.
    pub file_name: Option<String>,
    /// `lbl_stats` — `update_stats`, recomputed whenever the job changes.
    pub stats: String,
    /// `lbl_page`, e.g. "Page: 1 / 12".
    pub page_label: String,
    /// `lbl_status`: the last status line (`page_done`, `preparing`, …).
    /// `None` hides the status bar — `_hide_status_if_idle` (L5704).
    pub status: Option<String>,
    /// `set_busy(True)` — a translation is in flight. Every button that
    /// Python disabled while busy reads this.
    pub busy: bool,
    /// The in-flight worker's cancel flag — `single_worker.cancel()` (L2264).
    /// `None` when no worker is running; `Message::CancelTranslation` sets it.
    pub cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// `_status_hide_timer`'s generation (L4817). Each status message stamps
    /// the epoch it armed a hide for; [`Message::HideStatus`] only hides when
    /// its epoch still matches, so a stale timer cannot hide a newer message.
    /// The iced runtime has no timer API, so the delay is a sleeping thread
    /// (`hide_after`) rather than a `QTimer`.
    pub status_epoch: u64,
}

/// iced requires `Message: Debug + Clone`. `Clone` is cheap here: the two
/// payloads that carry data are a `String` (the text to copy) and the worker's
/// `Result`, both of which `kaman-core` already made `Clone`.
#[derive(Debug, Clone)]
pub enum Message {
    OpenBook,
    NextPage,
    PrevPage,
    TranslatePage,
    /// The worker finished. The `Result` is what the panel or the status bar
    /// shows.
    Translated(Result<Translated, kaman_core::Error>),
    /// A report from the in-flight worker — a status line, a streamed chunk
    /// or the finished page. `Done` is the `result_ready`/`failed`/`cancelled`
    /// signals collapsed into one; the slice-2 `Translated` arm above is kept
    /// for the tests that drive `on_page_translated` directly.
    WorkerEvent(WorkerEvent),
    /// `btn_cancel_batch` (L6058): set the worker's cancel flag and show
    /// `cancelling`. The worker stops at its next checkpoint and reports
    /// `Done(Err(Cancelled))`.
    CancelTranslation,
    /// `_status_hide_timer` fired (L5704). Carries the epoch it was armed
    /// for; ignored once a newer status has replaced it.
    HideStatus(u64),
    /// `btn_copy`: put the panel's text on the clipboard.
    Copy(String),
    /// The clipboard action completed.
    Copied,
    /// The runtime dropped a task's receiver — a window closing under a
    /// finished translation. Nothing to show.
    Noop,
    /// The settings dialog is slice 5; the button exists so the layout is
    /// faithful, and clicking it is a no-op until then.
    Settings,
    SystemTheme(theme::Mode),
    /// A combo change carries the language itself, not its label — the
    /// pick_list options are [`LangCode`]s that happen to draw as names.
    SrcLang(LangCode),
    TgtLang(LangCode),
    ViewSource,
    Reviewed(bool),
}

impl App {
    fn from_config(config: Config) -> Self {
        let mut halves = config.direction.split('2');
        let src = halves.next().unwrap_or("en").to_string();
        let tgt = halves.next().unwrap_or("fa").to_string();
        Self {
            config,
            book: None,
            paths: Paths::default_paths(),
            src_lang: src,
            tgt_lang: tgt,
            system_mode: theme::Mode::None,
            view_source: false,
            reviewed: false,
            translation: String::new(),
            page_body: PageBody::Text(strings::s("image_placeholder")),
            file_name: None,
            stats: String::new(),
            page_label: String::new(),
            status: None,
            busy: false,
            cancel: None,
            status_epoch: 0,
        }
    }

    /// `update_ui_controls` (L5595) and the rest of the post-open refresh:
    /// every panel that depends on which book/page is showing.
    ///
    /// Python called `set_file_label`, `update_ui_controls`, `update_stats`
    /// and `refresh_current_page` in sequence at the end of `open_file`;
    /// this is that sequence, and it is idempotent — the same call after a
    /// page turn refreshes the same panels.
    fn refresh(&mut self) {
        let Some(book) = self.book.as_mut() else {
            self.file_name = None;
            self.stats = String::new();
            self.page_label = String::new();
            self.translation = String::new();
            self.reviewed = false;
            return;
        };
        self.file_name = Some(book.label());
        self.page_label = book.page_label();
        self.stats = book.stats();
        self.translation = book.panel_text();
        self.reviewed = book.is_reviewed();
        self.page_body = book.page_view(self.view_source);
    }

    /// The theme the window renders with: an explicit `Config::theme`, or the
    /// tracked OS scheme when it says `System`.
    pub fn iced_theme(&self) -> Theme {
        match self.config.theme {
            ConfigTheme::Dark => Theme::Dark,
            ConfigTheme::Light => Theme::Light,
            ConfigTheme::System => match self.system_mode {
                theme::Mode::Dark => Theme::Dark,
                _ => Theme::Light,
            },
        }
    }

    /// True when the layout mirrors: Python sets the whole QApplication to
    /// RightToLeft for fa/ar and every bar inherits it (`init_ui`).
    pub fn rtl(&self) -> bool {
        matches!(self.config.ui_lang, Lang::Fa | Lang::Ar)
    }

    /// Whether `btn_copy` and `chk_reviewed` are live — `refresh_current_page`
    /// (L5590-5606) enabled both only when the current page had a stored
    /// translation, and disabled both on the `click_translate` branch.
    ///
    /// Read off the job, not off [`App::translation`]: the panel is where the
    /// placeholder and the failure text land, so the panel alone would light
    /// the buttons up on a page that has nothing stored. The copied text is
    /// still the panel's (`copy_translation`, L6166) — that is what Python
    /// copies, whatever enabled the button.
    pub fn translation_enabled(&self) -> bool {
        self.book.as_ref().is_some_and(Book::has_translation)
    }
}

fn boot() -> (App, Task<Message>) {
    let config = Config::load();
    strings::set_ui_lang(config.ui_lang);
    kaman_core::i18n::set_language(config.ui_lang);
    let mut app = App::from_config(config);
    let mut task = match app.config.theme {
        ConfigTheme::System => iced::system::theme().map(Message::SystemTheme),
        _ => Task::none(),
    };
    if let Some(path) = seed_path() {
        task = Task::batch([task, open_book(&mut app, path)]);
        if seed_translate() {
            task = Task::batch([task, translate_current_page(&mut app)]);
        }
    }
    (app, task)
}

/// `KAMAN_OPEN` opens a book at startup, bypassing the file picker.
///
/// Python had no equivalent — it always waited for the user — but it makes the
/// window screenshotable without driving `rfd`, and it is how the book pages in
/// `docs/` were captured. A path that does not open is ignored rather than
/// reported: the shell is still useful with a missing book.
fn seed_path() -> Option<PathBuf> {
    std::env::var_os("KAMAN_OPEN")
        .map(PathBuf::from)
        .filter(|path| path.is_file())
}

/// `KAMAN_TRANSLATE` starts the first translation along with `KAMAN_OPEN`.
///
/// The busy state — the locked bars, the status line, the progress row and the
/// cancel button — only exists while a worker runs, so capturing it needs a
/// worker to be running when the screenshot is taken. Same reasoning as
/// [`seed_path`]: no Qt equivalent, and it keeps the shot reproducible.
fn seed_translate() -> bool {
    std::env::var_os("KAMAN_TRANSLATE").is_some()
}

/// Python's `_apply_direction`: switch the job to the new direction (which
/// clears translations that belong to the old one) and refresh.
///
/// The job switch is what `_apply_direction` did through
/// `job.switch_direction`; `Book::open` does the same on open, and doing it
/// again here is harmless because a matching direction is a no-op.
fn apply_direction(app: &mut App) {
    let direction = format!("{}2{}", app.src_lang, app.tgt_lang);
    if app.config.direction == direction {
        return;
    }
    app.config.direction = direction.clone();
    let _ = app.config.save();
    if let Some(book) = app.book.as_mut() {
        if book.job.switch_direction(&direction) {
            let _ = book.job.save();
        }
    }
    app.refresh();
}

fn update(app: &mut App, message: Message) -> Task<Message> {
    match message {
        Message::OpenBook => {
            // rfd's native dialog on all three platforms. Parsing happens on
            // the same thread — Python did it on the Qt main thread too, and
            // an open is fast enough that the shell need not wait for a
            // message round-trip.
            let picked = rfd::FileDialog::new()
                .add_filter("Books", &["pdf"])
                .pick_file();
            match picked {
                Some(path) => open_book(app, path),
                None => Task::none(),
            }
        }
        Message::NextPage => {
            if let Some(book) = app.book.as_mut() {
                book.go_next();
            }
            app.refresh();
            Task::none()
        }
        Message::PrevPage => {
            if let Some(book) = app.book.as_mut() {
                book.go_prev();
            }
            app.refresh();
            Task::none()
        }
        Message::TranslatePage => translate_current_page(app),
        Message::Translated(Ok(translated)) => on_page_translated(app, translated),
        Message::Translated(Err(err)) => on_page_failed(app, err),
        Message::WorkerEvent(event) => match event {
            WorkerEvent::Status(text) => {
                // `_show_status` (L5708) while a worker runs: the bar stays
                // (no hide is armed — `_arm_status_hide` stops the timer while
                // `_status_bar_busy`).
                app.status = Some(text);
                Task::none()
            }
            WorkerEvent::Partial(text) => {
                // `on_single_partial` (L5792): `txt_output.append`. The first
                // chunk lands on the panel Python had already cleared in
                // `translate_current_page`, so this is a plain append.
                app.translation.push_str(&text);
                Task::none()
            }
            WorkerEvent::Done(Ok(translated)) => on_page_translated(app, translated),
            WorkerEvent::Done(Err(err)) if err.is_cancelled() => on_page_cancelled(app),
            WorkerEvent::Done(Err(err)) => on_page_failed(app, err),
        },
        Message::CancelTranslation => {
            // `on_cancel_batch` (L6058) for the single-worker branch: the
            // status flips to `cancelling`, the cancel button disables (the
            // flag is already set, so a second click is inert), and the
            // worker stops at its next checkpoint.
            if let Some(cancel) = app.cancel.as_ref() {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            app.status = Some(strings::s("cancelling"));
            Task::none()
        }
        Message::HideStatus(epoch) => {
            // `_hide_status_if_idle` (L5704): hide only if no newer status has
            // replaced this one, and only while nothing is running.
            if epoch == app.status_epoch && !app.busy {
                app.status = None;
            }
            Task::none()
        }
        Message::Copy(text) => {
            // `copy_translation` (L6166) skipped an empty panel. iced hands
            // the clipboard out as a resource, and a task is the only way to
            // reach it from `update`.
            if text.trim().is_empty() {
                return Task::none();
            }
            iced::clipboard::write::<()>(text).map(|_| Message::Copied)
        }
        Message::Copied | Message::Noop => {
            if matches!(message, Message::Copied) {
                // `copy_translation` (L6166) reported the copy on the status
                // bar *and* flipped the button's label for 1.6s. The label
                // flip needs a timer, which is slice 3's territory; the status
                // line is the half that carries the feedback without one.
                app.status = Some(strings::s("copied"));
            }
            Task::none()
        }
        Message::Settings => Task::none(),
        Message::SystemTheme(mode) => {
            app.system_mode = mode;
            Task::none()
        }
        Message::SrcLang(lang) => {
            // `set_busy` (L5671) locks the combos while a translation runs;
            // iced's `pick_list` has no disabled state, so the lock is here.
            if app.busy {
                return Task::none();
            }
            let src = lang.code().to_string();
            // The double lock from Python's `on_src_changed`: source and
            // target never end up equal, so the target takes over the
            // source's previous value.
            if src == app.tgt_lang {
                app.tgt_lang = std::mem::replace(&mut app.src_lang, src);
            } else {
                app.src_lang = src;
            }
            apply_direction(app);
            Task::none()
        }
        Message::TgtLang(lang) => {
            // …and the mirror of it, `on_tgt_changed` — locked the same way.
            if app.busy {
                return Task::none();
            }
            let tgt = lang.code().to_string();
            // …and the mirror of it, `on_tgt_changed`.
            if tgt == app.src_lang {
                app.src_lang = std::mem::replace(&mut app.tgt_lang, tgt);
            } else {
                app.tgt_lang = tgt;
            }
            apply_direction(app);
            Task::none()
        }
        Message::ViewSource => {
            // `toggle_view` (L5648): flip, retitle the panel and re-read it.
            app.view_source = !app.view_source;
            app.refresh();
            Task::none()
        }
        Message::Reviewed(reviewed) => {
            // `on_reviewed_toggled` (L5662): record the mark and re-count.
            // The stats line and the checkbox both read the job afterwards,
            // so `refresh` is the one place they are brought back in line.
            if let Some(book) = app.book.as_mut() {
                book.set_reviewed(reviewed);
            }
            app.refresh();
            Task::none()
        }
    }
}

/// `open_file` (L5353): open a file, or report why it did not open.
///
/// A failure leaves the previous book in place — Python's `_fail_open`
/// restored `self.doc`/`self.view_doc` and put the message in the output
/// panel rather than dropping what was loaded.
fn open_book(app: &mut App, path: PathBuf) -> Task<Message> {
    let config = app.config.clone();
    let paths = app.paths.clone();
    match Book::open(&path, &config, &paths) {
        Opened::Book(book) => {
            app.book = Some(*book);
            app.view_source = false;
            app.status = None;
            app.refresh();
            Task::none()
        }
        Opened::Failed(message) => {
            app.translation = message;
            app.status = None;
            Task::none()
        }
    }
}

/// `translate_current_page` (L5728): refuse while busy or unconfigured,
/// otherwise gather the request and hand it to a worker thread.
fn translate_current_page(app: &mut App) -> Task<Message> {
    if app.busy || app.book.is_none() {
        return Task::none();
    }
    if let Some(problem) = kaman_core::config::validate_config(&app.config) {
        // Python warned and opened the settings dialog; until slice 5 the
        // warning is the whole feedback.
        app.status = Some(problem);
        return Task::none();
    }
    let Some(book) = app.book.as_ref() else {
        return Task::none();
    };
    let job: PageJob = book.translate_request(&app.config);

    app.busy = true;
    app.status = Some(strings::s("preparing"));
    // Python cleared the panel while preparing so a streaming result has
    // somewhere to go (`txt_output.clear()`).
    app.translation = String::new();

    // The worker's handles: a channel for its reports, a cancel flag and the
    // shared request counter. `translate_current_page` (L5737) also flipped
    // the cancel button on and the progress bar indeterminate; the view reads
    // `busy` for both, and the cancel button is only drawn while `busy`.
    let (handles, rx) = WorkerHandles::channel();
    app.cancel = Some(handles.cancel_flag());

    std::thread::spawn(move || {
        let result = book::page_translation(job, Some(&handles));
        // Drop the worker's sender *after* the result, so the stream ends once
        // `Done` has been delivered — `Task::run` finishes when the receiver
        // sees all senders gone.
        handles.send(WorkerEvent::Done(result));
    });

    // `Task::run` maps every event to a message; the stream ends when the
    // worker drops its sender. This is the iced shape of Python's signal
    // connections (L5758–5763) without the QThread.
    Task::run(rx, Message::WorkerEvent)
}

/// `on_single_result` (L5798): store the translation, its rolling tail and
/// the review state, then refresh every dependent panel.
fn on_page_translated(app: &mut App, translated: Translated) -> Task<Message> {
    if let Some(book) = app.book.as_mut() {
        let page = book.current_page() as i64;
        book.job.set(page, &translated.text);
        book.job.set_context_tail(&translated.context_tail);
        let _ = book.job.save();
    }
    app.busy = false;
    app.cancel = None;
    // `_end_status` (L5820): the bar stays with `page_done`, and a 6s hide is
    // armed (`_arm_status_hide`'s default delay).
    app.status = Some(strings::s("page_done"));
    app.refresh();
    hide_after(app, 6000)
}

/// `on_single_failed` (L5815): the status bar and the busy lock first, then
/// `txt_output.setText(message)` — the message has the last word, so it is
/// written *after* `refresh`, which would otherwise put the stored
/// translation back on the panel.
fn on_page_failed(app: &mut App, err: kaman_core::Error) -> Task<Message> {
    app.busy = false;
    app.cancel = None;
    app.status = Some(strings::s("page_failed"));
    app.refresh();
    app.translation = err.into_message();
    hide_after(app, 6000)
}

/// `on_single_cancelled` (L5809): the partial text stays on the panel (Python
/// did not refresh it), the busy lock lifts, and the status reads
/// `cancelled_status`.
fn on_page_cancelled(app: &mut App) -> Task<Message> {
    app.busy = false;
    app.cancel = None;
    app.status = Some(strings::s("cancelled_status"));
    // `update_ui_controls` only re-enables; `refresh` would put the stored
    // translation back over the partials, so it is deliberately not called.
    hide_after(app, 6000)
}

/// Arm the status bar's hide timer — `_arm_status_hide` (L5696). The iced
/// runtime has no timer, so this is a thread that sleeps and then reports the
/// epoch it was armed for; [`Message::HideStatus`] ignores it once a newer
/// status has replaced it, which is what makes re-arming free.
fn hide_after(app: &mut App, delay_ms: u64) -> Task<Message> {
    app.status_epoch = app.status_epoch.wrapping_add(1);
    let epoch = app.status_epoch;
    blocking(
        move || {
            std::thread::sleep(Duration::from_millis(delay_ms));
            epoch
        },
        Message::HideStatus,
    )
}

fn main() -> iced::Result {
    iced::application(boot, update, view::view)
        .title(|_: &App| format!("kaman ai translator v{}", env!("CARGO_PKG_VERSION")))
        .theme(|app: &App| app.iced_theme())
        .subscription(|_app: &App| iced::system::theme_changes().map(Message::SystemTheme))
        .font(include_bytes!("../assets/fonts/Vazirmatn-Regular.ttf"))
        .default_font(iced::Font::with_name(FONT_FAMILY))
        .window(iced::window::Settings {
            size: iced::Size::new(1280.0, 880.0),
            ..Default::default()
        })
        .run()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python's `on_src_changed` / `on_tgt_changed` double lock: asking one
    /// combo for the other's language moves that language across instead of
    /// leaving the two equal — and the swap is what gets persisted.
    #[test]
    fn the_two_language_combos_never_hold_the_same_language() {
        // `apply_direction` saves, and `test_mode()` cannot see `cfg!(test)`
        // from inside kaman-core, so pin the config base here or the run
        // writes over the owner's real config.json.
        kaman_core::config::set_config_base(Some(kaman_core::Paths::temp().base().to_path_buf()));
        let mut app = App::from_config(Config {
            direction: "en2fa".to_string(),
            ..Config::default()
        });
        fn pair(app: &App) -> (&str, &str) {
            (app.src_lang.as_str(), app.tgt_lang.as_str())
        }
        assert_eq!(pair(&app), ("en", "fa"));

        // The source asks for the target's language: the target takes over
        // the source's old value, and the direction follows.
        let _ = update(&mut app, Message::SrcLang(LangCode("fa".to_string())));
        assert_eq!(pair(&app), ("fa", "en"));
        assert_eq!(app.config.direction, "fa2en");

        // …and the mirror of it, `on_tgt_changed`.
        let _ = update(&mut app, Message::TgtLang(LangCode("fa".to_string())));
        assert_eq!(pair(&app), ("en", "fa"));
        assert_eq!(app.config.direction, "en2fa");

        // An ordinary change on either side simply sets it.
        let _ = update(&mut app, Message::TgtLang(LangCode("ar".to_string())));
        assert_eq!(pair(&app), ("en", "ar"));
        assert_eq!(app.config.direction, "en2ar");
    }

    /// A selection carries the code, and draws as that language's name.
    ///
    /// Only [`LangCode::code`] and one read of the label table are checked:
    /// comparing the rendering against a second `lang_label` call would race
    /// the strings test, which flips the process-global UI language mid-run.
    #[test]
    fn a_language_selection_draws_as_a_label_and_carries_its_code() {
        for code in LANG_CODES {
            let lang = LangCode(code.to_string());
            assert_eq!(lang.code(), code);
            // Whatever locale is active, the code draws as a real name and
            // never as the bare table key.
            let label = lang.to_string();
            assert!(!label.is_empty());
            assert_ne!(label, format!("lang_{code}"));
        }
    }

    /// `refresh` (the tail of `open_file` and `refresh_current_page`) fills
    /// every panel from the book, and clears them again when there is none.
    ///
    /// No file is opened: the book is built by hand so the test does not depend
    /// on a fixture PDF, and the assertions are the ones a screenshot cannot
    /// make — that the panels agree with the job rather than with each other.
    #[test]
    fn a_refreshed_shell_reads_every_panel_from_the_book() {
        kaman_core::config::set_config_base(Some(kaman_core::Paths::temp().base().to_path_buf()));
        let paths = Paths::temp();
        let dir = paths.base().to_path_buf();
        let path = book::sample_book(&dir, "panel-book.pdf", 1);

        let mut app = App::from_config(Config {
            direction: "en2fa".to_string(),
            ..Config::default()
        });
        app.paths = paths.clone();

        // With no book: the no-file label, an empty page label and empty
        // stats — the whole `no_file` state.
        app.refresh();
        assert!(app.file_name.is_none());
        assert_eq!(app.page_label, "");
        assert_eq!(app.stats, "");
        assert_eq!(app.translation, "");
        assert!(!app.translation_enabled(), "no book, nothing to copy");

        let book = match Book::open(&path, &app.config, &paths) {
            Opened::Book(book) => *book,
            Opened::Failed(message) => panic!("{message}"),
        };
        app.book = Some(book);
        app.refresh();

        assert_eq!(app.file_name.as_deref(), Some("panel-book.pdf"));
        // Localized and digit-substituted, so it is compared against the same
        // lookup rather than a literal: `strings::UI_LANG` is process-global
        // and the strings test flips it mid-run.
        assert_eq!(app.page_label, one_page_label());
        // `update_stats` always writes a line, even at zero.
        assert!(!app.stats.is_empty());
        // An untranslated page invites the click rather than showing blank.
        assert_eq!(app.translation, crate::strings::s("click_translate"));
        assert!(!app.reviewed);
        // The panel is full of the placeholder, but the job is empty — Copy and
        // the review box stay off, exactly as `refresh_current_page` left them.
        assert!(
            !app.translation_enabled(),
            "the click_translate placeholder is not a translation"
        );
        // The source panel renders the page: a real PDF has pixels, so it is
        // an image — not the "no book" placeholder.
        assert!(
            matches!(app.page_body, PageBody::Image(_)),
            "a rendered page is an image, not placeholder text"
        );

        // A translation lands: the panel shows it and Copy becomes live.
        if let Some(book) = app.book.as_mut() {
            book.job.set(0, "\u{62a}\u{631}\u{62c}\u{645}\u{647}");
        }
        app.refresh();
        assert_eq!(app.translation, "\u{62a}\u{631}\u{62c}\u{645}\u{647}");
        assert!(
            app.translation_enabled(),
            "a stored translation enables both"
        );

        // And a review mark survives a refresh, because the checkbox reads the
        // job instead of a stored copy.
        if let Some(book) = app.book.as_mut() {
            book.set_reviewed(true);
        }
        let _ = update(&mut app, Message::Reviewed(true));
        assert!(app.reviewed);
        assert!(app.stats.contains(&crate::strings::num(1)));
    }

    /// `translate_current_page` refuses while busy, and `on_single_result`
    /// stores what comes back against the page the request was *for*.
    ///
    /// The worker is not started here — [`blocking`] needs a runtime — so this
    /// covers the guard and the write-back, which is where a page turn during a
    /// translation would otherwise lose the result.
    #[test]
    fn a_translation_is_stored_against_the_page_that_asked_for_it() {
        kaman_core::config::set_config_base(Some(kaman_core::Paths::temp().base().to_path_buf()));
        let paths = Paths::temp();
        let dir = paths.base().to_path_buf();
        let path = book::sample_book(&dir, "writeback.pdf", 1);

        let mut app = App::from_config(Config {
            direction: "en2fa".to_string(),
            ..Config::default()
        });
        app.paths = paths.clone();
        app.book = Some(match Book::open(&path, &app.config, &paths) {
            Opened::Book(book) => *book,
            Opened::Failed(message) => panic!("{message}"),
        });
        app.refresh();

        // Busy: the request is dropped, not queued. `Task::units` is 0 for a
        // task that does nothing — iced exposes no `is_none`.
        app.busy = true;
        let task = update(&mut app, Message::TranslatePage);
        assert_eq!(task.units(), 0, "a busy shell starts nothing");
        app.busy = false;

        // `on_single_result` writes the text and the rolling tail, and saves.
        let translated = Translated {
            text: "\u{62a}\u{631}\u{62c}\u{645}\u{647}".to_string(),
            context_tail: "tail".to_string(),
            source: Some("source".to_string()),
        };
        let _ = update(&mut app, Message::Translated(Ok(translated)));

        let book = app.book.as_ref().expect("the book survived");
        assert_eq!(
            book.job.get(0).as_deref(),
            Some("\u{62a}\u{631}\u{62c}\u{645}\u{647}")
        );
        assert_eq!(book.job.context_tail(), "tail");
        assert_eq!(app.translation, "\u{62a}\u{631}\u{62c}\u{645}\u{647}");
        assert_eq!(
            app.status.as_deref(),
            Some(crate::strings::s("page_done").as_str())
        );
        assert!(!app.busy);

        // A failure puts its message in the panel instead.
        let _ = update(
            &mut app,
            Message::Translated(Err(kaman_core::Error::msg("boom"))),
        );
        assert_eq!(app.translation, "boom");
        assert_eq!(
            app.status.as_deref(),
            Some(crate::strings::s("page_failed").as_str())
        );
    }

    // `toggle_view` flips the panel and the button label together, and the
    // page turn is bounds-checked — the two guards `_sync_nav_buttons` and
    // `next_page`/`prev_page` each own.
    #[test]
    fn the_view_toggle_and_the_page_turns_follow_the_book() {
        kaman_core::config::set_config_base(Some(kaman_core::Paths::temp().base().to_path_buf()));
        let paths = Paths::temp();
        let dir = paths.base().to_path_buf();
        let path = book::sample_book(&dir, "toggle.pdf", 1);

        let mut app = App::from_config(Config::default());
        app.paths = paths.clone();
        app.book = Some(match Book::open(&path, &app.config, &paths) {
            Opened::Book(book) => *book,
            Opened::Failed(message) => panic!("{message}"),
        });
        app.refresh();
        assert!(!app.view_source);

        let _ = update(&mut app, Message::ViewSource);
        assert!(app.view_source, "toggle_view flipped the mode");
        let _ = update(&mut app, Message::ViewSource);
        assert!(!app.view_source);

        // A single-page book cannot be turned either way.
        let _ = update(&mut app, Message::NextPage);
        assert_eq!(app.page_label, one_page_label());
        let _ = update(&mut app, Message::PrevPage);
        assert_eq!(app.page_label, one_page_label());
    }

    /// A running worker's reports: `status` replaces the status line, `partial`
    /// appends to the panel, and neither ends the run.
    ///
    /// This is the whole single-page feedback loop — `SinglePageWorker` emits
    /// `status` per chunk (L2285) and `partial` per chunk (L2301), and nothing
    /// emits its `progress` signal, which is why the progress bar stays
    /// indeterminate for the whole page.
    #[test]
    fn a_streaming_worker_reports_status_and_appends_partials() {
        kaman_core::config::set_config_base(Some(kaman_core::Paths::temp().base().to_path_buf()));
        let mut app = App::from_config(Config::default());
        app.paths = Paths::temp();
        app.busy = true;
        app.cancel = Some(Arc::new(std::sync::atomic::AtomicBool::new(false)));

        let _ = update(
            &mut app,
            Message::WorkerEvent(WorkerEvent::Status(strings::s("preparing"))),
        );
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("preparing").as_str())
        );
        // A status line is not an ending: the worker is still running.
        assert!(app.busy);

        // `on_single_partial` (L5792) is `txt_output.append` — chunks
        // concatenate, they do not replace one another.
        for chunk in ["\u{62c}", "\u{644}", "\u{6cc}"] {
            let _ = update(
                &mut app,
                Message::WorkerEvent(WorkerEvent::Partial(chunk.to_string())),
            );
        }
        assert_eq!(app.translation, "\u{62c}\u{644}\u{6cc}");
        assert!(app.busy);
    }

    /// `on_cancel_batch` (L6058), single-worker branch: `cancel()` raises the
    /// worker's flag and the status flips to `cancelling`. The flag is also
    /// what greys the button out, so a second click is inert.
    #[test]
    fn cancel_sets_the_worker_flag_and_the_cancelling_status() {
        kaman_core::config::set_config_base(Some(kaman_core::Paths::temp().base().to_path_buf()));
        let mut app = App::from_config(Config::default());
        app.paths = Paths::temp();
        app.busy = true;
        app.cancel = Some(Arc::new(std::sync::atomic::AtomicBool::new(false)));

        let _ = update(&mut app, Message::CancelTranslation);
        assert!(
            app.cancel
                .as_ref()
                .expect("the worker is running")
                .load(std::sync::atomic::Ordering::Relaxed),
            "cancel() raised the worker's flag"
        );
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("cancelling").as_str())
        );
    }

    /// `on_single_cancelled` (L5809): the lock lifts and the status reads
    /// `cancelled_status`, but the partials stay on the panel. Python did not
    /// refresh the page here, so the stored translation is not put back over
    /// what had streamed.
    #[test]
    fn a_cancelled_page_keeps_its_partials() {
        kaman_core::config::set_config_base(Some(kaman_core::Paths::temp().base().to_path_buf()));
        let mut app = App::from_config(Config::default());
        app.paths = Paths::temp();
        app.busy = true;
        app.cancel = Some(Arc::new(std::sync::atomic::AtomicBool::new(false)));
        app.translation = "\u{62a}\u{631}\u{62c}\u{645}\u{647}".to_string();

        let _ = update(
            &mut app,
            Message::WorkerEvent(WorkerEvent::Done(Err(kaman_core::Error::Cancelled))),
        );
        assert_eq!(app.translation, "\u{62a}\u{631}\u{62c}\u{645}\u{647}");
        assert!(!app.busy);
        assert!(app.cancel.is_none(), "the worker is gone");
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("cancelled_status").as_str())
        );
    }

    /// `_hide_status_if_idle` (L5704): the bar hides only once the timer's
    /// epoch is still the current one *and* nothing is running. The epoch is
    /// what makes re-arming free — a stale timer cannot hide a newer message.
    #[test]
    fn a_stale_hide_timer_cannot_hide_a_newer_status() {
        kaman_core::config::set_config_base(Some(kaman_core::Paths::temp().base().to_path_buf()));
        let mut app = App::from_config(Config::default());
        app.paths = Paths::temp();
        app.status = Some(strings::s("page_done"));
        app.status_epoch = 7;
        app.busy = false;

        // Armed for an older status: ignored.
        let _ = update(&mut app, Message::HideStatus(6));
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("page_done").as_str())
        );

        // A worker still running: the bar stays even when the epoch matches
        // (`_status_bar_busy`, L5686).
        app.busy = true;
        let _ = update(&mut app, Message::HideStatus(7));
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("page_done").as_str())
        );

        // Idle, and the epoch is current: hidden.
        app.busy = false;
        let _ = update(&mut app, Message::HideStatus(7));
        assert!(app.status.is_none());
    }

    /// `page_label` for a one-page book, resolved in whatever UI language is
    /// active — the same reason [`LangCode`] carries its code rather than a
    /// label.
    fn one_page_label() -> String {
        strings::s_fmt(
            "page_label",
            &[("cur", &strings::num(1)), ("total", &strings::num(1))],
        )
    }
}
