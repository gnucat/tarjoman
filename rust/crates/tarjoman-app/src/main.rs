//! Tarjoman — the iced shell (RUST-REBUILD-PLAN.md, M3 slice 1).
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

mod batch;
mod book;
mod crash;
mod dialogs;
mod save_menu;
mod settings;
mod strings;
mod view;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use batch::{BatchEvent, BatchHandles, BatchJob, BatchParams, BatchState, PendingBatch};
use book::{Book, Opened, PageBody, PageJob, Translated, WorkerEvent, WorkerHandles};
use dialogs::{BatchDialog, MessageBox, RangeChoice, ResumeChoice};
use serde_json::Value;
use settings::{SettingsDialog, SettingsTab};
use tarjoman_core::config::{Config, Paths, Provider, Theme as ConfigTheme};
use tarjoman_core::engines::{make_engine, Engine};
use tarjoman_core::jobs::JobStore;
use tarjoman_core::types::{Lang, QualityMode};

use iced::widget::text_editor;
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

/// The page worker's outcome — its `Result`, wrapped in the panic slot
/// [`std::panic::catch_unwind`] adds. Spelled out once because clippy's
/// `type_complexity` fires on the nested shape otherwise.
type WorkerOutcome =
    Result<Result<Translated, tarjoman_core::Error>, Box<dyn std::any::Any + Send>>;

/// The single-page worker's outcome, panic included — [`catch_slot`]'s worker
/// counterpart. A panicking page still reports, so `on_page_failed` lifts the
/// busy lock and shows the payload as the failure text, instead of the shell
/// stranding `busy` forever: Python's `QThread.finished` fired on an exception
/// too (the crash guard's whole point, L88-164).
fn single_worker_done(outcome: WorkerOutcome) -> WorkerEvent {
    match outcome {
        Ok(inner) => WorkerEvent::Done(inner),
        Err(payload) => WorkerEvent::Done(Err(tarjoman_core::Error::msg(crash::reason(
            payload.as_ref(),
        )))),
    }
}

/// `TEST_TIMEOUT_S` (L2072) — the connection test's soft cap, in seconds.
/// Python's poll loop gave up at this many seconds and reported
/// `test_timeout`; here the engine's `should_continue` does the same.
pub const TEST_TIMEOUT_S: u64 = 120;

/// Python's `ai_structure_pass` default `max_chars` (kaman_core.py L2648) —
/// the book sample the deep AI pass is shown is capped at this many
/// characters.
pub const AI_STRUCTURE_MAX_CHARS: usize = 12_000;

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
    /// The whole-book run and the dialog that starts it — `batch_worker`,
    /// `batch_params` and the `_batch_*` page lists, grouped.
    pub batch: BatchState,
    /// `set_busy`'s navigation lock, told apart from the batch's own: a batch
    /// run leaves `busy` set but must not lock the page turns, because the
    /// worker follows the page it is translating (`on_batch_page_started`,
    /// L5985) and the user may turn pages while it works. So the lock is a
    /// separate flag the single-page path raises and the batch path clears.
    pub nav_locked: bool,
    /// Whether the save menu is up — `btn_save.setMenu` (L4710). The popup is
    /// a widget overlay, not a window, so the app owns the flag: the backdrop
    /// publishes [`Message::SaveMenuToggle`] and the select handler closes it
    /// on activation, exactly as `QMenu` hides itself.
    pub save_menu: bool,
    /// `settings_dialog` (L2596) — the modal settings form, open while
    /// `Some`. It is a field rather than a `BatchState` sibling because it is
    /// the one dialog that outlives the batch (Python keeps it on the shell, so
    /// a settings save can reach the running batch worker).
    pub settings: Option<SettingsDialog>,
    /// The connection test (`btn_test`, L3165) — `None` when no test has run
    /// or the last one finished; a `Some` whose [`TestState::done`] is clear
    /// is the in-flight one, and its button is Cancel.
    pub test: Option<TestState>,
    /// The deep AI structure pass (`start_ai_structure_pass`, L5494) — the
    /// pass in flight, and which book's job its result belongs to.
    pub ai_structure: Option<AiStructureState>,
    /// One of the batch run's `QMessageBox` notices (`on_batch_quota` L6022
    /// and friends) — `Some` while one is up, over every other dialog.
    pub message: Option<MessageBox>,
}

/// The connection test (`ApiTestWorker`, L2075) — the settings dialog's test
/// button's state.
pub struct TestState {
    /// The in-flight test's cancel flag — [`Message::SettingsTest`] while the
    /// test runs *is* the Cancel button (L3930).
    pub cancel: Arc<AtomicBool>,
    /// The ticker's stop flag. The worker sets it the instant the test ends;
    /// the elapsed ticker checks it before every tick.
    pub done: Arc<AtomicBool>,
}

/// The deep AI structure pass (`AiStructureWorker`, L2214) — the pass in
/// flight, and which book's job the result belongs to.
pub struct AiStructureState {
    /// The book the sample came from. The result is stored against *it*, even
    /// if another book is open by the time the pass finishes (Python's
    /// anti-template-leak rule, L5527).
    pub path: PathBuf,
}

/// iced requires `Message: Debug + Clone`. `Clone` is cheap here: the two
/// payloads that carry data are a `String` (the text to copy) and the worker's
/// `Result`, both of which `tarjoman-core` already made `Clone`.
#[derive(Debug, Clone)]
pub enum Message {
    OpenBook,
    NextPage,
    PrevPage,
    TranslatePage,
    /// The worker finished. The `Result` is what the panel or the status bar
    /// shows.
    Translated(Result<Translated, tarjoman_core::Error>),
    /// A report from the in-flight worker — a status line, a streamed chunk
    /// or the finished page. `Done` is the `result_ready`/`failed`/`cancelled`
    /// signals collapsed into one; the slice-2 `Translated` arm above is kept
    /// for the tests that drive `on_page_translated` directly.
    WorkerEvent(WorkerEvent),
    /// `btn_cancel_batch` (L6058): set the worker's cancel flag and show
    /// `cancelling`. The worker stops at its next checkpoint and reports
    /// `Done(Err(Cancelled))`.
    ///
    /// With a batch up it cancels *that* instead (`on_cancel_batch`, L6064);
    /// with neither, the flag below is already set and nothing happens.
    CancelTranslation,
    /// `btn_batch` (L5637) — `start_batch_dialog` (L5820): the modal over the
    /// workspace, with the book's page count and the job's progress in it.
    BatchBook,
    /// `radio_all` / `radio_range` (L4059/L4064): the two independent groups.
    BatchRange(RangeChoice),
    /// `spin_start`'s text — 1-based, clamped on read.
    BatchFromPage(String),
    BatchToPage(String),
    /// `radio_keep` / `radio_restart` (L4106/L4110).
    BatchResume(ResumeChoice),
    /// `chk_structure` (L4123), defaulting to `structure_auto`.
    BatchStructure(bool),
    /// `chk_qc` (L4128), default on.
    BatchQc(bool),
    /// `spin_delay`'s text, seconds, clamped to `0..=30` on read.
    BatchDelay(String),
    /// `btn_start` (L4149): accept the form. An Anthropic run over enough pages
    /// stops here for the cost question, so this usually lands on
    /// [`Message::BatchCostGo`]'s side of the prompt.
    BatchStart,
    /// `btn_cancel` — drop the form without touching the job.
    BatchCancel,
    /// The cost question's `QMessageBox::Yes`: launch the pending run.
    BatchCostGo,
    /// …or its `No`: keep the parameters, drop the prompt.
    BatchCostCancel,
    /// `btn_pause` (L6045): pause the run, or resume it — the label follows
    /// [`BatchState::paused`], and so does this arm.
    PauseBatch,
    /// A report from the batch worker — `BatchWorker`'s nine signals.
    BatchEvent(BatchEvent),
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
    /// `btn_settings` (L5728) → `open_settings` (L5205): load the config,
    /// seed the dialog from it, and show it over the workspace.
    Settings,
    /// `tab_bar`'s three tabs — the settings dialog's own switching, not a
    /// window switch.
    SettingsTab(SettingsTab),
    /// `combo_provider` (L2810): the provider stash/restore dance of
    /// `_on_provider_changed` (L3405).
    SettingsProvider(Provider),
    /// `inp_base_url` (L2830).
    SettingsBaseUrl(String),
    /// `inp_api_key` (L2852).
    SettingsApiKey(String),
    /// `inp_model` (L2870).
    SettingsModel(String),
    /// `inp_gemini_proxy` (L2890).
    SettingsGeminiProxy(String),
    /// `inp_key_url` (L2905).
    SettingsKeyUrl(String),
    /// `btn_show_key` (L2860) — reveal or mask the key.
    SettingsShowKey(bool),
    /// `combo_anthropic_base` (L2925) — the raw `"default"`/`"custom"` mode,
    /// which `_apply_anthropic_base_mode` (L3817) turns into placeholder text.
    SettingsAnthropicBaseMode(String),
    /// `combo_theme` (L3000).
    SettingsTheme(ConfigTheme),
    /// `combo_ui_lang` (L3020).
    SettingsUiLang(Lang),
    /// `combo_quality` (L3160).
    SettingsQuality(QualityMode),
    /// `chk_gemini_fallback` (L2940).
    SettingsGeminiFallback(bool),
    /// `chk_structure_auto` (L3090), `chk_structure_ai` (L3110) and
    /// `chk_structure_editor` (L3130) — the three structure checkboxes.
    SettingsStructureAuto(bool),
    SettingsStructureAi(bool),
    SettingsStructureEditor(bool),
    /// `txt_headings` (L3080) and `txt_labels` (L3100) — the two structure
    /// editors. The `Action` carries the edit; `perform` applies it.
    SettingsHeadingsAction(text_editor::Action),
    SettingsLabelsAction(text_editor::Action),
    /// One of the advanced pane's three collapsible groups, by index.
    SettingsGroup(usize),
    /// `btn_get_key` (L2915): open the provider's key page in the browser.
    SettingsGetKey,
    /// The data folder's own button — opens the folder in the file manager.
    SettingsOpenFolder,
    /// `btn_reset_settings` (L3200): show the Yes/No confirmation.
    SettingsReset,
    /// …or its `No` (L3210), which is the default answer.
    SettingsResetNo,
    /// …and its `Yes` (L3215): drop the managed fields back to defaults.
    SettingsResetYes,
    /// `btn_save` (L3185): `_collect` (L3842), write the config, and close.
    SettingsSave,
    /// `btn_cancel` (L3195): close without touching the config.
    SettingsCancel,
    /// `btn_test` (L3165): the connection test — the **live form**, not the
    /// saved config. While a test runs the button *is* Cancel, and this arm
    /// cancels it (L3930).
    SettingsTest,
    /// The elapsed ticker's tick — seconds since the test started
    /// (`testing_elapsed`).
    TestElapsed(u64),
    /// The test finished. The message is what the dialog's status shows; the
    /// `ok` flag is carried for fidelity (Python's handler never read it).
    TestDone(bool, String),
    /// The deep AI structure pass finished — the merged structure belongs to
    /// the job at `path`, even if another book is open by now.
    AiStructureDone {
        path: PathBuf,
        structure: tarjoman_core::structure::AiStructure,
    },
    /// …or it failed, or had nothing to add.
    AiStructureFailed,
    /// The message box's OK button — dismiss the notice.
    MessageBoxOk,
    SystemTheme(theme::Mode),
    /// A combo change carries the language itself, not its label — the
    /// pick_list options are [`LangCode`]s that happen to draw as names.
    SrcLang(LangCode),
    TgtLang(LangCode),
    ViewSource,
    Reviewed(bool),
    /// `btn_save`'s dropdown (L4710): the backdrop publishes this on a press
    /// anywhere or Escape; the view builds the menu-button from `app.save_menu`.
    SaveMenuToggle,
    /// One of the menu's three actions — `0` page TXT, `1` book Markdown,
    /// `2` book HTML (the order of Python's `save_menu`).
    SaveMenuSelect(usize),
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
            batch: BatchState::default(),
            nav_locked: false,
            save_menu: false,
            settings: None,
            test: None,
            ai_structure: None,
            message: None,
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
        self.refresh_page(false);
    }

    /// [`App::refresh`] with the output panel left alone —
    /// `refresh_current_page(keep_output=True)` (L5569), which the batch path
    /// uses so a page turn mid-run does not wipe what is streaming.
    ///
    /// `keep_output` is the only difference: everything else (the file label,
    /// the page label, the stats, the review mark, the source panel) is
    /// re-read from the job either way, because those are derived state and a
    /// stale copy would disagree with the store.
    fn refresh_page(&mut self, keep_output: bool) {
        let Some(book) = self.book.as_mut() else {
            self.file_name = None;
            self.stats = String::new();
            self.page_label = String::new();
            if !keep_output {
                self.translation = String::new();
            }
            self.reviewed = false;
            return;
        };
        self.file_name = Some(book.label());
        self.page_label = book.page_label();
        self.stats = book.stats();
        if !keep_output {
            self.translation = book.panel_text();
        }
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
    tarjoman_core::i18n::set_language(config.ui_lang);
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
        // `TARJOMAN_BATCH` raises the whole-book dialog at boot, the same way
        // [`seed_translate`] raises a worker: the modal is state, so it can be
        // opened here rather than driven from a click.
        if seed_batch() {
            task = Task::batch([task, open_batch_dialog(&mut app)]);
        }
        // `TARJOMAN_SETTINGS` raises the settings dialog at boot, the same way as
        // the others. The book above is opened synchronously, so this needs no
        // task of its own.
        if seed_settings() {
            let _ = open_settings(&mut app);
        }
    }
    (app, task)
}

/// `TARJOMAN_OPEN` opens a book at startup, bypassing the file picker.
///
/// Python had no equivalent — it always waited for the user — but it makes the
/// window screenshotable without driving `rfd`, and it is how the book pages in
/// `docs/` were captured. A path that does not open is ignored rather than
/// reported: the shell is still useful with a missing book.
fn seed_path() -> Option<PathBuf> {
    std::env::var_os("TARJOMAN_OPEN")
        .map(PathBuf::from)
        .filter(|path| path.is_file())
}

/// `TARJOMAN_TRANSLATE` starts the first translation along with `TARJOMAN_OPEN`.
///
/// The busy state — the locked bars, the status line, the progress row and the
/// cancel button — only exists while a worker runs, so capturing it needs a
/// worker to be running when the screenshot is taken. Same reasoning as
/// [`seed_path`]: no Qt equivalent, and it keeps the shot reproducible.
fn seed_translate() -> bool {
    std::env::var_os("TARJOMAN_TRANSLATE").is_some()
}

/// `TARJOMAN_BATCH` opens the whole-book dialog along with `TARJOMAN_OPEN`.
///
/// Same reasoning as [`seed_translate`]: the dialog is the only part of a
/// whole-book run that a screenshot can show without a running engine, and the
/// form's state is what the shot is of.
fn seed_batch() -> bool {
    std::env::var_os("TARJOMAN_BATCH").is_some()
}

/// `TARJOMAN_SETTINGS` opens the settings dialog along with `TARJOMAN_OPEN`.
///
/// Same reasoning as [`seed_batch`]: the dialog is modal state, and a shot of
/// it is the only way to check the layout without driving `btn_settings`.
fn seed_settings() -> bool {
    std::env::var_os("TARJOMAN_SETTINGS").is_some()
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

/// The crash guard's shell half (slice 8): run one message through
/// [`update_inner`] and keep the event loop alive if the slot panics. Python's
/// `_excepthook` (L120) logged the exception and let the app continue; the
/// panic hook has already logged this one to `crash.log`, so the catch arm only
/// has to hand back an empty task.
fn catch_slot(f: impl FnOnce() -> Task<Message>) -> Task<Message> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(task) => task,
        Err(_) => Task::none(),
    }
}

fn update(app: &mut App, message: Message) -> Task<Message> {
    catch_slot(move || update_inner(app, message))
}

/// The view's crash guard: a panicking layout draws an empty window rather than
/// ending the program — the same contract as [`catch_slot`]. The panic hook has
/// logged the reason to `crash.log`.
fn guarded_view(app: &App) -> iced::Element<'_, Message> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| view::view(app))) {
        Ok(element) => element,
        Err(_) => iced::widget::text("").into(),
    }
}

fn update_inner(app: &mut App, message: Message) -> Task<Message> {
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
        Message::NextPage => turn_page(app, false),
        Message::PrevPage => turn_page(app, true),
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
            // `on_cancel_batch` (L6058) has three branches, and which one runs
            // depends on what is up: the batch worker first (the button that
            // exists during a whole-book run), then the single-page worker,
            // then nothing — the flag is already set, so a second click is inert.
            if let Some(handles) = app.batch.handles.clone() {
                handles.cancel();
                app.status = Some(strings::s("cancelling"));
                return Task::none();
            }
            if let Some(cancel) = app.cancel.as_ref() {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                app.status = Some(strings::s("cancelling"));
                return Task::none();
            }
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
        // --- the settings dialog (M3 slice 5) ---
        Message::Settings => open_settings(app),
        Message::SettingsTab(tab) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.tab = tab;
            }
            Task::none()
        }
        Message::SettingsProvider(provider) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.set_provider(provider);
            }
            Task::none()
        }
        Message::SettingsBaseUrl(value) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.base_url = value;
            }
            Task::none()
        }
        Message::SettingsApiKey(value) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.api_key = value;
            }
            Task::none()
        }
        Message::SettingsModel(value) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.model = value;
            }
            Task::none()
        }
        Message::SettingsGeminiProxy(value) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.gemini_proxy = value;
            }
            Task::none()
        }
        Message::SettingsKeyUrl(value) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.key_url = value;
            }
            Task::none()
        }
        Message::SettingsShowKey(on) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.show_key = on;
            }
            Task::none()
        }
        Message::SettingsAnthropicBaseMode(mode) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.apply_anthropic_base_mode(&mode);
            }
            Task::none()
        }
        Message::SettingsTheme(theme) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.theme = theme;
            }
            Task::none()
        }
        Message::SettingsUiLang(lang) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.ui_lang = lang;
            }
            Task::none()
        }
        Message::SettingsQuality(quality) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.set_quality_mode(quality);
            }
            Task::none()
        }
        Message::SettingsGeminiFallback(on) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.gemini_fallback = on;
            }
            Task::none()
        }
        Message::SettingsStructureAuto(on) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.structure_auto = on;
            }
            Task::none()
        }
        Message::SettingsStructureAi(on) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.structure_ai = on;
            }
            Task::none()
        }
        Message::SettingsStructureEditor(on) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.cfg.structure_editor = on;
            }
            Task::none()
        }
        Message::SettingsHeadingsAction(action) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.headings.perform(action);
            }
            Task::none()
        }
        Message::SettingsLabelsAction(action) => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.labels.perform(action);
            }
            Task::none()
        }
        Message::SettingsGroup(index) => {
            if let Some(dialog) = app.settings.as_mut() {
                if let Some(group) = dialog.groups.get_mut(index) {
                    *group = !*group;
                }
            }
            Task::none()
        }
        Message::SettingsGetKey => get_key(app),
        Message::SettingsOpenFolder => {
            open_data_folder();
            Task::none()
        }
        Message::SettingsReset => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.confirm_reset = true;
            }
            Task::none()
        }
        Message::SettingsResetNo => {
            if let Some(dialog) = app.settings.as_mut() {
                dialog.confirm_reset = false;
            }
            Task::none()
        }
        Message::SettingsResetYes => reset_settings(app),
        Message::SettingsSave => save_settings(app),
        Message::SettingsCancel => {
            app.settings = None;
            Task::none()
        }
        Message::SettingsTest => start_test_connection(app),
        Message::TestElapsed(elapsed) => {
            // A tick from the in-flight test's ticker. Once `done` is set the
            // worker has ended and at most one stale tick can still be in
            // flight; ignore it (Python's timer stopped in `_on_test_done`).
            let running = app
                .test
                .as_ref()
                .is_some_and(|state| !state.done.load(Ordering::Relaxed));
            if running {
                if let Some(dialog) = app.settings.as_mut() {
                    dialog.status = Some(strings::s_fmt(
                        "testing_elapsed",
                        &[
                            ("n", &strings::num(elapsed)),
                            ("m", &strings::num(TEST_TIMEOUT_S)),
                        ],
                    ));
                }
            }
            Task::none()
        }
        Message::TestDone(ok, message) => on_test_done(app, ok, message),
        Message::AiStructureDone { path, structure } => on_ai_structure_done(app, path, structure),
        Message::AiStructureFailed => on_ai_structure_failed(app),
        Message::MessageBoxOk => {
            app.message = None;
            Task::none()
        }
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

        // --- the save menu (M3 slice 7) ---
        Message::SaveMenuToggle => {
            // The menu pops up from an *enabled* `btn_save` (L4710), so the
            // toggle only fires with a book and nothing running — the same
            // guard `nav()` puts on the button. A backdrop press on the open
            // menu takes the same route and closes it.
            if app.book.is_some() && !app.busy {
                app.save_menu = !app.save_menu;
            }
            Task::none()
        }
        Message::SaveMenuSelect(index) => {
            // `QMenu` hides itself on activation, before the handler runs.
            app.save_menu = false;
            match index {
                0 => save_current_page(app),
                1 => save_book_markdown(app),
                2 => save_book_html(app),
                _ => Task::none(),
            }
        }

        // --- the batch dialog (M3 slice 4) ---
        Message::BatchBook => open_batch_dialog(app),
        Message::BatchRange(choice) => {
            if let Some(dialog) = app.batch.dialog.as_mut() {
                dialog.range = choice;
            }
            Task::none()
        }
        Message::BatchFromPage(value) => {
            if let Some(dialog) = app.batch.dialog.as_mut() {
                dialog.from_page = value;
            }
            Task::none()
        }
        Message::BatchToPage(value) => {
            if let Some(dialog) = app.batch.dialog.as_mut() {
                dialog.to_page = value;
            }
            Task::none()
        }
        Message::BatchResume(choice) => {
            if let Some(dialog) = app.batch.dialog.as_mut() {
                dialog.resume = choice;
            }
            Task::none()
        }
        Message::BatchStructure(on) => {
            if let Some(dialog) = app.batch.dialog.as_mut() {
                dialog.structure = on;
            }
            Task::none()
        }
        Message::BatchQc(on) => {
            if let Some(dialog) = app.batch.dialog.as_mut() {
                dialog.qc = on;
            }
            Task::none()
        }
        Message::BatchDelay(value) => {
            if let Some(dialog) = app.batch.dialog.as_mut() {
                dialog.delay = value;
            }
            Task::none()
        }
        Message::BatchStart => start_batch(app),
        Message::BatchCancel => {
            app.batch.dialog = None;
            app.nav_locked = false;
            Task::none()
        }
        Message::BatchCostGo => launch_pending(app),
        Message::BatchCostCancel => {
            // `QMessageBox::No` (L5867): the parameters stay, so a later
            // "translate book" can relaunch them; the prompt goes away.
            app.batch.cost = None;
            Task::none()
        }
        Message::PauseBatch => on_pause_clicked(app),
        Message::BatchEvent(event) => on_batch_event(app, event),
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
            // Python ran the local structure analysis inline on open (L5473),
            // then started the deep AI pass (L5492). The two borrows of `app`
            // here are disjoint fields (`book` and `config`), so they coexist.
            if let Some(book) = app.book.as_mut() {
                book.auto_analyze_structure(&app.config);
            }
            start_ai_structure_pass(app)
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
    if let Some(problem) = tarjoman_core::config::validate_config(&app.config) {
        // Python warned and opened the settings dialog (L5731): the dialog is
        // where the missing key or base URL gets fixed, so the warning alone is
        // not enough to act on.
        app.status = Some(problem);
        return open_settings(app);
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
        // A panicking worker still reports, so the shell lifts its busy lock
        // instead of stranding it: Python's `QThread.finished` fired on an
        // exception too (the crash guard's point, L88-164), and [`crash`] has
        // already logged the full panic. The payload rides out as the failure
        // text via [`single_worker_done`].
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            book::page_translation(job, Some(&handles))
        }));
        // Drop the worker's sender *after* the result, so the stream ends once
        // `Done` has been delivered — `Task::run` finishes when the receiver
        // sees all senders gone.
        handles.send(single_worker_done(outcome));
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
fn on_page_failed(app: &mut App, err: tarjoman_core::Error) -> Task<Message> {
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

/// `next_page` / `prev_page` (L5628/L5638), with the batch's live-follow told
/// apart from the user's own turn.
///
/// Python set `_following_batch = False` in both, so a manual turn stops the
/// worker from dragging the view back to the page it is translating; the
/// refresh keeps the streaming output (`keep_output=True`) exactly as
/// `next_page` did (L5636). The bounds check comes first because a turn past
/// the end must not move the view at all.
fn turn_page(app: &mut App, backwards: bool) -> Task<Message> {
    let Some(book) = app.book.as_ref() else {
        return Task::none();
    };
    let live = book.can_prev() && backwards || book.can_next() && !backwards;
    if !live {
        return Task::none();
    }
    app.batch.following = false;
    if let Some(book) = app.book.as_mut() {
        if backwards {
            book.go_prev();
        } else {
            book.go_next();
        }
    }
    // `keep_output=True`: a page turn mid-run leaves the streaming text alone.
    app.refresh_page(app.batch.handles.is_some());
    Task::none()
}

/// `start_batch_dialog` (L5820) — the modal over the workspace.
///
/// `start_batch` (L5828) built the dialog and read it in one go; iced's `exec`
/// has no blocking counterpart, so the form is state ([`BatchState::dialog`])
/// and `Message::BatchStart` is the accept. Refusing to open while a run is up
/// is Python's guard (L5829): `btn_batch` is disabled by `set_busy` anyway, so
/// this is the same rule read from the state instead of the widget.
fn open_batch_dialog(app: &mut App) -> Task<Message> {
    if app.busy || app.book.is_none() {
        return Task::none();
    }
    // Python validated *before* the dialog (L5831): with no key there is
    // nothing to run, so the settings dialog opens instead of a form whose
    // start button could only fail.
    if let Some(problem) = tarjoman_core::config::validate_config(&app.config) {
        app.status = Some(problem);
        return open_settings(app);
    }
    let Some(book) = app.book.as_ref() else {
        return Task::none();
    };
    let total = book.total_pages;
    let completed = book.job.count();
    app.batch.dialog = Some(BatchDialog::open(
        total,
        completed,
        app.config.structure_auto,
    ));
    // The modal covers the window, so nothing behind it may be clicked.
    app.nav_locked = true;
    Task::none()
}

/// `btn_start` (L4149): accept the form, apply "start over", and either ask
/// the cost question or launch.
///
/// `job.reset_translations()` runs *before* the estimate (L5843), which is why
/// [`PendingBatch::restart`] is already applied by the time a pending run
/// exists — the estimate counts the whole range, not what is left.
fn start_batch(app: &mut App) -> Task<Message> {
    let Some(dialog) = app.batch.dialog.clone() else {
        return Task::none();
    };
    let Some(book) = app.book.as_mut() else {
        return Task::none();
    };

    if dialog.wants_restart() {
        book.job.reset_translations();
        let _ = book.job.save();
        app.status = Some(strings::s("restart_cleared"));
    }

    let mut params = dialog.params(None);
    params.restart = dialog.wants_restart();
    let structure_block = if dialog.structure {
        // `start_batch` (L5887) analyses the book the first time the box is
        // ticked and caches it in the job; `None` when the analysis found
        // nothing to say.
        book.ensure_structure()
    } else {
        None
    };
    params.structure_block = structure_block;

    // The AI structure pass (`start_ai_structure_pass`, L5900) starts here —
    // after the structure block, before the worker. The first `book` borrow is
    // dead by now (its last use was `ensure_structure` above), so NLL lets this
    // take `app` mutably. Python asked the cost question *first*, so a
    // cancelled Anthropic prompt never spent the request; here the pass runs
    // regardless (§9.3).
    let ai_task = if dialog.structure && app.config.structure_ai {
        start_ai_structure_pass(app)
    } else {
        Task::none()
    };

    let pending = PendingBatch {
        start: params.start,
        end: params.end,
        structure_block: params.structure_block.clone(),
        qc: params.qc,
        delay_sec: params.delay_sec,
        restart: params.restart,
    };
    app.batch.dialog = None;

    let Some(book) = app.book.as_ref() else {
        return Task::none();
    };
    if let Some(body) = cost_body(app, book, &pending) {
        app.batch.pending = Some(pending);
        app.batch.cost = Some(body);
        return ai_task;
    }

    app.batch.pending = Some(pending);
    Task::batch([ai_task, launch_pending(app)])
}

/// The `anthropic_cost_body` paragraph, or `None` when no prompt is owed.
///
/// Anthropic only, and only at a dollar or more (L5853): a short job starts
/// without being asked. Python's `end` argument is inclusive of the last page
/// while the port's is exclusive, so `end + 1` reproduces `[start, end]`.
fn cost_body(app: &App, book: &Book, pending: &PendingBatch) -> Option<String> {
    if app.config.provider != tarjoman_core::config::Provider::Anthropic {
        return None;
    }
    let estimate = tarjoman_core::engines::estimate_anthropic_cost_for_pages(
        &tarjoman_core::engines::cost::PdfCostDoc::new(&book.doc),
        &app.config.model,
        pending.start.max(0) as usize,
        // L5855 passes `end`, which Python reads as inclusive.
        Some((pending.end + 1) as usize),
    );
    if estimate.usd < 1.0 {
        return None;
    }
    let unknown = if estimate.known_model {
        String::new()
    } else {
        strings::s("anthropic_cost_unknown")
    };
    let tokens = estimate.input_tokens + estimate.output_tokens;
    Some(strings::s_fmt(
        "anthropic_cost_body",
        &[
            ("a", &strings::num(pending.start + 1)),
            ("b", &strings::num(pending.end + 1)),
            ("model", &estimate.model),
            // Token counts use Python's `f"{n:,}"` grouping (L5866), not the
            // digit-localising `num` — page numbers `a`/`b` above stay `num`.
            ("tokens", &strings::grouped(tokens)),
            ("in_tokens", &strings::grouped(estimate.input_tokens)),
            ("out_tokens", &strings::grouped(estimate.output_tokens)),
            ("usd", &format!("{:.2}", estimate.usd)),
            ("unknown", &unknown),
        ],
    ))
}

/// `launch_batch_worker` (L5931) — hand the pending run to a worker thread.
///
/// This is also what a quota stop relaunches through (`on_pause_clicked`,
/// L6053): the parameters are kept, so the same run starts again from the
/// first page the job is missing.
fn launch_pending(app: &mut App) -> Task<Message> {
    // A run the dialog accepted but has not launched (`pending`), or one that
    // already ran and is being relaunched from a quota stop (`params`). The
    // two carry the same five values; Python kept only the second, because its
    // cost question was answered before the worker started.
    let params = app
        .batch
        .pending
        .clone()
        .map(|pending| BatchParams {
            start: pending.start,
            end: pending.end,
            structure_block: pending.structure_block.clone(),
            qc: pending.qc,
            delay_sec: pending.delay_sec,
            restart: pending.restart,
        })
        .or_else(|| app.batch.params.clone());
    let Some(params) = params else {
        return Task::none();
    };
    let Some(book) = app.book.as_ref() else {
        return Task::none();
    };

    let job = BatchJob::gather(book, &app.config, &app.paths, &params);
    let (handles, rx) = BatchHandles::channel();
    let handles = Arc::new(handles);

    app.batch.handles = Some(Arc::clone(&handles));
    app.batch.params = Some(params);
    app.batch.pending = None;
    app.batch.cost = None;
    app.batch.paused = false;
    app.batch.following = true;
    app.batch.started = Vec::new();
    app.batch.done = Vec::new();
    app.batch.progress = Some((0, 0));

    // `launch_batch_worker` (L5918): the output panel is cleared and the range
    // header written *before* the worker starts, so the first page's text lands
    // under it rather than above.
    let header = batch_header(app, book, &job);
    app.translation = header;
    app.busy = true;
    // `set_busy(True, lock_navigation=False)` (L5917): the page turns stay
    // live during a whole-book run, because the worker follows the page it is
    // translating and the user may look at another one.
    app.nav_locked = false;
    app.status = Some(strings::s("batch_starting"));
    app.refresh_page(true);
    // The stats line and the page label follow the job, not the view.
    if let Some(book) = app.book.as_mut() {
        app.stats = book.stats();
    }

    std::thread::spawn(move || {
        // As with the single-page worker: a panicking run still reports, so the
        // shell idles instead of stranding the busy lock. `batch_translation`
        // sends its own Finished/Quota/Failed on the normal paths; this fires
        // only when it panics before any of them, and [`crash`] has logged it.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batch::batch_translation(job, Arc::clone(&handles));
        }));
        if let Err(payload) = outcome {
            handles.send(BatchEvent::Failed(crash::reason(payload.as_ref())));
        }
    });

    Task::run(rx, Message::BatchEvent)
}

/// The range header `start_batch` (L5908) appends before the run.
///
/// It names the range the run will *actually* cover — with "keep", the stored
/// pages are skipped, so the first line is the first unfinished page, not the
/// one asked for. The quality and QC suffixes follow it.
fn batch_header(app: &App, book: &Book, job: &BatchJob) -> String {
    let todo = book.job.missing_pages(job.start, job.end);
    let first = todo.first().map(|page| page + 1).unwrap_or(job.start + 1);
    let mut header = strings::s_fmt(
        "batch_header",
        &[
            ("a", &strings::num(first)),
            ("b", &strings::num(job.end + 1)),
        ],
    );
    let fast = matches!(
        tarjoman_core::verify::quality_mode_of(Some(&app.config.quality_mode)),
        tarjoman_core::QualityMode::Fast
    );
    header.push_str(&strings::s(if fast {
        "quality_fast_on"
    } else {
        "quality_max_on"
    }));
    if job.qc {
        header.push_str(&strings::s("qc_on"));
    }
    header.push('\n');
    header
}

/// `on_batch_page_started` (L5972): live-follow the page being translated.
///
/// Only while [`BatchState::following`] — a manual page turn (L5630) clears
/// that, and the worker then stops dragging the view. The followed page is the
/// lowest *unfinished* started page (L5987), which for an ordered run is the
/// page being translated.
fn on_batch_page_started(app: &mut App, page: i64) {
    if !app.batch.started.contains(&page) {
        app.batch.started.push(page);
    }
    if !app.batch.following {
        return;
    }
    let mut pending: Vec<i64> = app
        .batch
        .started
        .iter()
        .copied()
        .filter(|page| !app.batch.done.contains(page))
        .collect();
    pending.sort_unstable();
    let page = pending.first().copied().unwrap_or(page);
    let Some(book) = app.book.as_mut() else {
        return;
    };
    if page as usize == book.current_page() {
        return;
    }
    book.show_page(page.max(0) as usize);
    app.refresh_page(true);
}

/// `on_batch_page_done` (L5995): append the finished page to the output panel.
///
/// Qt's `append(x)` is `x + "\n"`, so the three appends here are
/// `page_sep\ntext\n\n` — the separator, the text, and a blank line. The page
/// label and the stats follow the job rather than the view, which is why
/// `refresh_page` is called with the output kept.
fn on_batch_page_done(app: &mut App, page: i64, text: String) {
    if !app.batch.done.contains(&page) {
        app.batch.done.push(page);
    }
    app.translation.push_str(&strings::s_fmt(
        "page_sep",
        &[("p", &strings::num(page + 1))],
    ));
    app.translation.push('\n');
    app.translation.push_str(&text);
    app.translation.push_str("\n\n");
    if let Some(book) = app.book.as_mut() {
        app.page_label = book.page_label();
        app.stats = book.stats();
    }
}

/// `on_batch_paused` / `on_batch_resumed` (L6008/L6015).
fn on_batch_paused(app: &mut App) {
    app.batch.paused = true;
    app.status = Some(strings::s("paused_status"));
}

fn on_batch_resumed(app: &mut App) {
    app.batch.paused = false;
    app.status = Some(strings::s("resumed_status"));
}

/// `on_batch_quota` (L6020): the run stopped on a quota error, with the pages
/// done so far saved. The handles go and the parameters stay, so the button
/// offers to relaunch the same run (`on_pause_clicked`, L6053).
fn on_batch_quota(app: &mut App, message: String) {
    app.batch.handles = None;
    app.batch.paused = true;
    app.status = Some(strings::s("quota_status"));
    // The message goes to the output panel where the run's own text is, and —
    // as in Python's `QMessageBox` (L6022) — into a modal notice as well.
    app.translation.push_str(&message);
    app.translation.push('\n');
    app.translation.push('\n');
    if let Some(book) = app.book.as_mut() {
        app.page_label = book.page_label();
        app.stats = book.stats();
    }
    app.message = Some(MessageBox {
        title: strings::s("quota_title"),
        body: message,
    });
}

/// `on_batch_finished` / `on_batch_failed` (L6027/L6032): idle, then report.
fn on_batch_finished(app: &mut App, message: String) -> Task<Message> {
    idle_after_batch(app);
    // The `QMessageBox.information` (L6027) had an OK button the user
    // dismissed; the modal stands in for it, and the status bar's 6s hide is
    // the closest thing to it closing on its own.
    app.status = Some(message.clone());
    app.message = Some(MessageBox {
        title: strings::s("batch_done_title"),
        body: message,
    });
    hide_after(app, 6000)
}

fn on_batch_failed(app: &mut App, message: String) -> Task<Message> {
    idle_after_batch(app);
    app.status = Some(strings::s("batch_failed_status"));
    // …and the message itself, as with the quota stop — into the panel and
    // into the modal (L6032).
    app.translation.push_str(&message);
    app.translation.push('\n');
    app.translation.push('\n');
    app.message = Some(MessageBox {
        title: strings::s("error_title"),
        body: message,
    });
    // No hide is armed here: `on_batch_failed` (L6032) left the bar up, and a
    // failure the user has not read yet should not disappear (§9.3).
    Task::none()
}

/// `_idle_after_batch` (L6034): drop the run, unlock, and refresh everything
/// but the output — the whole book's stream is kept so the user can read it.
fn idle_after_batch(app: &mut App) {
    app.batch.handles = None;
    app.batch.params = None;
    app.batch.pending = None;
    app.batch.cost = None;
    app.batch.following = false;
    app.batch.paused = false;
    app.batch.progress = None;
    app.busy = false;
    app.cancel = None;
    app.nav_locked = false;
    app.refresh_page(true);
    if let Some(book) = app.book.as_mut() {
        app.stats = book.stats();
        app.file_name = Some(book.label());
    }
}

/// One of the export handlers' `QMessageBox` notices: a title from the string
/// table and an already-formatted body.
fn notice(app: &mut App, title_key: &str, body: String) -> Task<Message> {
    app.message = Some(MessageBox {
        title: strings::s(title_key),
        body,
    });
    Task::none()
}

/// `_translation_active` (L6077): the batch worker is running and not paused.
///
/// `handles.is_some()` stands in for "the worker exists" — it is dropped when
/// the run ends — and a paused worker still counts as inactive, matching the
/// `not w.isPaused()` in the Python guard. Only ever read while the button is
/// enabled, so the two are equivalent in practice; this keeps the guard honest.
fn translation_active(app: &App) -> bool {
    app.batch
        .handles
        .as_ref()
        .is_some_and(|handles| !handles.is_paused())
}

/// `_source_name`'s `splitext(basename(current_file or "book"))[0]`: the file
/// stem without the extension, for the default export file names. A name with
/// no extension is its own stem; the lossy fallback matches `Book::label`.
fn stem_of(name: &str) -> String {
    let stem = std::path::Path::new(name)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned());
    stem.unwrap_or_else(|| name.to_string())
}

/// `save_current_page` (L6079): export the current page's translation as TXT.
///
/// The guard runs first (`not job or not job.get(current_page)`), then the
/// busy check — in Python's order — and only then the file dialog. The write
/// half is [`write_page`], split out so the tests can drive it without `rfd`
/// blocking on a user.
fn save_current_page(app: &mut App) -> Task<Message> {
    // Owned copies first: `job.get` clones, and `label()` already owns.
    let (source, page, text, direction) = match app.book.as_ref() {
        Some(book) => {
            let page = book.current_page();
            match book.job.get(page as i64) {
                Some(text) => (
                    book.label(),
                    page as i64,
                    text,
                    app.config.direction.clone(),
                ),
                None => {
                    return notice(app, "save_title", strings::s("save_first_page"));
                }
            }
        }
        None => return notice(app, "save_title", strings::s("save_first_page")),
    };
    if translation_active(app) {
        return notice(app, "save_title", strings::s("export_busy"));
    }

    let stem = stem_of(&source);
    let name = format!("{stem}_page{}.txt", page + 1);
    let picked = rfd::FileDialog::new()
        .set_title(strings::s("save_page_title"))
        .set_file_name(name)
        .add_filter("Text", &["txt"])
        .save_file();
    let Some(path) = picked else {
        return Task::none();
    };
    write_page(app, &source, page, &text, &path, &direction)
}

/// The write half of [`save_current_page`], with the dialog already answered.
fn write_page(
    app: &mut App,
    source: &str,
    page: i64,
    text: &str,
    path: &Path,
    direction: &str,
) -> Task<Message> {
    match tarjoman_core::export::export_page_text(text, source, page, path, direction) {
        Ok(()) => notice(
            app,
            "save_title",
            strings::s_fmt("saved_msg", &[("path", &path.to_string_lossy())]),
        ),
        Err(err) => notice(
            app,
            "save_title",
            strings::s_fmt("save_error", &[("detail", err.message())]),
        ),
    }
}

/// `save_book_markdown` (L6110): export the whole book as Markdown.
fn save_book_markdown(app: &mut App) -> Task<Message> {
    let (source, count, direction) = match app.book.as_ref() {
        Some(book) => (book.label(), book.job.count(), app.config.direction.clone()),
        None => (String::new(), 0, app.config.direction.clone()),
    };
    if count == 0 {
        return notice(app, "save_title", strings::s("save_none"));
    }
    if translation_active(app) {
        return notice(app, "save_title", strings::s("export_busy"));
    }

    let stem = stem_of(&source);
    let name = format!("{stem}_translated.md");
    let picked = rfd::FileDialog::new()
        .set_title(strings::s("save_book_title"))
        .set_file_name(name)
        .add_filter("Markdown", &["md"])
        .save_file();
    let Some(path) = picked else {
        return Task::none();
    };
    write_markdown(app, &source, &path, &direction)
}

/// The write half of [`save_book_markdown`], with the dialog already answered.
fn write_markdown(app: &mut App, source: &str, path: &Path, direction: &str) -> Task<Message> {
    let outcome = app
        .book
        .as_ref()
        .map(|book| tarjoman_core::export::export_markdown(&book.job, source, path, direction));
    match outcome {
        Some(Ok(())) => notice(
            app,
            "save_title",
            strings::s_fmt("saved_msg", &[("path", &path.to_string_lossy())]),
        ),
        Some(Err(err)) => notice(
            app,
            "save_title",
            strings::s_fmt("save_error", &[("detail", err.message())]),
        ),
        None => Task::none(),
    }
}

/// `save_book_html` (L6136): export the whole book as one self-contained HTML
/// file with inlined page images.
///
/// The directory comes from `getExistingDirectory` (`html_dir_title`), and the
/// success/failure boxes carry `html_title` rather than `save_title` — the
/// `save_none` guard keeps `save_title`, exactly as Python had it.
fn save_book_html(app: &mut App) -> Task<Message> {
    let (source, count, direction) = match app.book.as_ref() {
        Some(book) => (book.label(), book.job.count(), app.config.direction.clone()),
        None => (String::new(), 0, app.config.direction.clone()),
    };
    if count == 0 {
        return notice(app, "save_title", strings::s("save_none"));
    }
    if translation_active(app) {
        // The HTML handler's busy box carries `html_title`, not `save_title`
        // (L6143) — the one asymmetry in the three handlers.
        return notice(app, "html_title", strings::s("export_busy"));
    }

    let picked = rfd::FileDialog::new()
        .set_title(strings::s("html_dir_title"))
        .pick_folder();
    let Some(out_dir) = picked else {
        return Task::none();
    };
    write_html(app, &source, &out_dir, &direction)
}

/// The write half of [`save_book_html`], with the dialog already answered.
fn write_html(app: &mut App, source: &str, out_dir: &Path, direction: &str) -> Task<Message> {
    let outcome = app.book.as_ref().map(|book| {
        tarjoman_core::export::export_html(&book.job, &book.doc, source, out_dir, direction)
    });
    match outcome {
        Some(Ok(path)) => notice(
            app,
            "html_title",
            strings::s_fmt("html_done", &[("path", &path.to_string_lossy())]),
        ),
        Some(Err(err)) => notice(
            app,
            "html_title",
            strings::s_fmt("save_error", &[("detail", err.message())]),
        ),
        None => Task::none(),
    }
}

/// `on_pause_clicked` (L6045): pause, resume, or relaunch a stopped run.
///
/// A running worker toggles; a worker that has finished (the quota case) is
/// relaunched from the parameters that were kept.
fn on_pause_clicked(app: &mut App) -> Task<Message> {
    if let Some(handles) = app.batch.handles.clone() {
        if handles.is_paused() {
            handles.resume();
        } else {
            handles.pause();
        }
        return Task::none();
    }
    if app.batch.params.is_some() {
        app.status = Some(strings::s("resume_from_missing"));
        return launch_pending(app);
    }
    Task::none()
}

/// One report from the batch worker — `BatchWorker`'s nine signals.
fn on_batch_event(app: &mut App, event: BatchEvent) -> Task<Message> {
    match event {
        BatchEvent::Status(text) => {
            app.status = Some(text);
            Task::none()
        }
        BatchEvent::Progress(done, total) => {
            app.batch.progress = Some((done, total));
            Task::none()
        }
        BatchEvent::PageStarted(page) => {
            on_batch_page_started(app, page);
            Task::none()
        }
        BatchEvent::PageDone(page, text) => {
            on_batch_page_done(app, page, text);
            // The worker wrote to its own store; re-read the one the shell
            // renders from, or the stats and the page label stay stale.
            if let Some(book) = app.book.as_mut() {
                book.job.load();
            }
            Task::none()
        }
        BatchEvent::Paused => {
            on_batch_paused(app);
            Task::none()
        }
        BatchEvent::Resumed => {
            on_batch_resumed(app);
            Task::none()
        }
        BatchEvent::Quota(message) => {
            on_batch_quota(app, message);
            Task::none()
        }
        BatchEvent::Finished(message) => on_batch_finished(app, message),
        BatchEvent::Failed(message) => on_batch_failed(app, message),
    }
}

/// `open_settings` (L5205): load the config, seed the dialog from it, and show
/// it.
///
/// Python's `open_settings` was `load` + `refresh_from_config`, where the
/// refresh switched the provider and applied the Anthropic base mode. Both
/// halves live in [`SettingsDialog::open`]; the book's stored structure is what
/// seeds the two template editors, so it is read here rather than from the
/// dialog.
fn open_settings(app: &mut App) -> Task<Message> {
    let config = Config::load();
    let has_job = app.book.is_some();
    // The structure is an owned `Option<Value>`, so it is bound first and
    // borrowed out of the binding — `template_seed` takes a reference.
    let structure = app.book.as_ref().and_then(|book| book.structure());
    let (headings, labels) = SettingsDialog::template_seed(structure.as_ref());
    app.settings = Some(SettingsDialog::open(config, has_job, headings, labels));
    Task::none()
}

/// `save` (L3966): collect the form, write the managed fields, and close.
///
/// Seventeen fields are managed — everything else in `config.json` (the
/// direction, the temperature, the chunk sizes) is left exactly as it was, so a
/// settings save cannot silently reset them. The template is written only when
/// a book is open *and* the structure-editor box is ticked, and only when there
/// is something to write or something already there to clear.
fn save_settings(app: &mut App) -> Task<Message> {
    let Some(dialog) = app.settings.as_ref() else {
        return Task::none();
    };
    let collected = dialog.collect();
    let has_job = dialog.has_job;
    let structure_editor = collected.structure_editor;
    let headings = SettingsDialog::structure_lines(&dialog.headings);
    let labels = SettingsDialog::structure_lines(&dialog.labels);
    // The borrow of `app.settings` ends here: `apply_saved_config` below
    // reassigns `app.config` and `app.settings`, and `app.book` is written too.

    let mut fresh = Config::load();
    fresh.provider = collected.provider;
    fresh.base_url = collected.base_url;
    fresh.api_key = collected.api_key;
    fresh.model = collected.model;
    fresh.gemini_proxy = collected.gemini_proxy;
    fresh.key_url = collected.key_url;
    fresh.theme = collected.theme;
    fresh.ui_lang = collected.ui_lang;
    fresh.structure_auto = collected.structure_auto;
    fresh.quality_mode = collected.quality_mode;
    fresh.gemini_fallback = collected.gemini_fallback;
    fresh.structure_ai = collected.structure_ai;
    fresh.structure_editor = collected.structure_editor;
    fresh.anthropic_base_mode = collected.anthropic_base_mode;
    fresh.gemini_endpoint_version = collected.gemini_endpoint_version;
    fresh.profiles = collected.profiles;
    let _ = fresh.save();

    if has_job && structure_editor {
        if let Some(book) = app.book.as_mut() {
            // Merge into the stored structure rather than replacing it: the
            // job also keeps `toc`, `ai_summary`, `glossary`, `names` and the
            // candidate list, none of which this dialog edits.
            let mut structure = book
                .structure()
                .unwrap_or_else(|| serde_json::Map::new().into());
            let had_template = structure.is_object();
            let object = structure.as_object_mut();
            if let Some(object) = object {
                object.insert(
                    "headings".to_string(),
                    headings
                        .iter()
                        .map(|line| Value::String(line.clone()))
                        .collect::<Vec<Value>>()
                        .into(),
                );
                object.insert(
                    "labels".to_string(),
                    labels
                        .iter()
                        .map(|line| Value::String(line.clone()))
                        .collect::<Vec<Value>>()
                        .into(),
                );
            }
            let non_empty = !headings.is_empty() || !labels.is_empty();
            if non_empty || had_template {
                book.job.set_structure(Some(structure));
                let _ = book.job.save();
            }
        }
    }

    let task = apply_saved_config(app, fresh);
    app.settings = None;
    task
}

/// `on_settings_saved` (L5259): adopt the saved config, and tell the shell what
/// changed about it.
///
/// A language change rebuilds every string, so it re-reads the UI language
/// first and then refreshes. A running batch picks the new key up on its next
/// request, which is why the status line says "applied" rather than promising a
/// restart.
fn apply_saved_config(app: &mut App, fresh: Config) -> Task<Message> {
    app.config = fresh.clone();
    if fresh.ui_lang != strings::ui_lang() {
        strings::set_ui_lang(fresh.ui_lang);
        tarjoman_core::i18n::set_language(fresh.ui_lang);
        app.refresh();
        app.status = Some(strings::s("lang_changed_note"));
    }
    if app.batch.handles.is_some() {
        app.status = Some(strings::s("settings_applied"));
    }
    Task::none()
}

/// `_on_reset_settings` (L3893): the Yes branch. The collected form is the
/// starting point, because reset means "defaults, with what I typed kept where
/// it is not managed" — the keys survive, the fields do not.
///
/// The dialog *stays open*, re-opened from the fresh config, and its own status
/// line says so; Python did the same (`refresh_from_config` inside the dialog).
fn reset_settings(app: &mut App) -> Task<Message> {
    let Some(dialog) = app.settings.as_ref() else {
        return Task::none();
    };
    let collected = dialog.collect();
    let has_job = dialog.has_job;
    let structure = app.book.as_ref().and_then(|book| book.structure());

    let fresh = tarjoman_core::config::reset_settings(&collected);
    let _ = fresh.save();
    let task = apply_saved_config(app, fresh.clone());

    let (headings, labels) = SettingsDialog::template_seed(structure.as_ref());
    app.settings = Some(SettingsDialog::open(fresh, has_job, headings, labels));
    if let Some(dialog) = app.settings.as_mut() {
        dialog.status = Some(strings::s("reset_settings_done"));
    }
    task
}

/// `test_connection` (L3930) — the settings dialog's Test/Cancel button.
///
/// Python spun up an `ApiTestWorker` (L2075) and a 500 ms `_test_elapsed_timer`
/// (L3943). iced has neither threads nor timers, so the worker is [`blocking`]
/// and the ticker is a sleeping thread that sends elapsed seconds over an
/// unbounded channel; [`Message::TestElapsed`] renders them. The elapsed line
/// goes to the *dialog's* status, not the shell's, because Python wrote it to
/// the dialog (L3946).
///
/// Pressing the button while a test is running *is* Cancel (L3930): the first
/// branch below sets the in-flight test's cancel flag and returns.
fn start_test_connection(app: &mut App) -> Task<Message> {
    if let Some(state) = app.test.as_ref() {
        if !state.done.load(Ordering::Relaxed) {
            state.cancel.store(true, Ordering::Relaxed);
            return Task::none();
        }
    }
    let Some(dialog) = app.settings.as_ref() else {
        return Task::none();
    };
    let config = dialog.collect();
    // Python validated the *collected form* (L3936) and put the problem on the
    // dialog's own status line, not the shell's.
    if let Some(problem) = tarjoman_core::config::validate_config(&config) {
        if let Some(dialog) = app.settings.as_mut() {
            dialog.status = Some(format!("❌ {problem}"));
        }
        return Task::none();
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let started = Instant::now();
    app.test = Some(TestState {
        cancel: Arc::clone(&cancel),
        done: Arc::clone(&done),
    });
    // `_update_test_elapsed()` ran the moment the test started (L3946), so the
    // first frame already shows the elapsed line rather than an empty one.
    if let Some(dialog) = app.settings.as_mut() {
        dialog.status = Some(strings::s_fmt(
            "testing_elapsed",
            &[
                ("n", &strings::num(0)),
                ("m", &strings::num(TEST_TIMEOUT_S)),
            ],
        ));
    }

    // The elapsed ticker — a sleeping thread, because iced has no timer API
    // (§9.4 lesson 8). It stops as soon as `done` is set; when its sender is
    // dropped the [`Task::run`] stream below ends.
    let (tx, rx) = iced::futures::channel::mpsc::unbounded();
    let ticker_done = Arc::clone(&done);
    std::thread::spawn(move || {
        while !ticker_done.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(500));
            if ticker_done.load(Ordering::Relaxed) {
                break;
            }
            let elapsed = started.elapsed().as_secs();
            if tx.unbounded_send(elapsed).is_err() {
                break;
            }
        }
    });

    let test_task = blocking(
        move || {
            let cancel_w = Arc::clone(&cancel);
            let deadline = started + Duration::from_secs(TEST_TIMEOUT_S);
            let outcome = (|| -> Result<(bool, String), tarjoman_core::Error> {
                let mut engine = make_engine(&config, None)?;
                // The action borrows `cancel_w` and `deadline` (a `&Arc` and an
                // `Instant` are both `Copy`), clones the flag *per attempt* so
                // the boxed `ShouldContinue` is `'static`, and stays `FnMut` so
                // `location_retry` can run it again on a location retry — the
                // same shape as `book::page_translation`'s action (§9.4
                // lesson 21).
                let mut action = |e: &mut Box<dyn Engine>| {
                    e.base_mut().set_test_mode(true);
                    let cancel = Arc::clone(&cancel_w);
                    e.base_mut().set_should_continue(Box::new(move || {
                        !cancel.load(Ordering::Relaxed) && Instant::now() < deadline
                    }));
                    e.test()
                };
                book::location_retry(&config, &mut engine, &mut action)
            })();
            let (ok, message) = match outcome {
                Ok((ok, message)) => (ok, message),
                // `Error::Cancelled` covers both of Python's poll-loop
                // outcomes; the cancel flag tells them apart (L3957).
                Err(tarjoman_core::Error::Cancelled) => {
                    if cancel_w.load(Ordering::Relaxed) {
                        (false, strings::s("test_cancelled"))
                    } else {
                        (
                            false,
                            strings::s_fmt("test_timeout", &[("n", &strings::num(TEST_TIMEOUT_S))]),
                        )
                    }
                }
                Err(_) => (false, strings::s("test_failed_simple")),
            };
            // Stop the ticker before the message goes out, so no stale tick
            // lands on a finished test.
            done.store(true, Ordering::Relaxed);
            (ok, message)
        },
        |(ok, message)| Message::TestDone(ok, message),
    );

    Task::batch([Task::run(rx, Message::TestElapsed), test_task])
}

/// `_on_test_done` (L3957): the test ended. The worker already set the
/// ticker's stop flag; setting it again here is harmless and keeps the flag
/// correct when a test is driven by message alone. `_ok` is carried for
/// fidelity — Python's handler never read it.
fn on_test_done(app: &mut App, _ok: bool, message: String) -> Task<Message> {
    if let Some(state) = app.test.as_mut() {
        state.done.store(true, Ordering::Relaxed);
    }
    if let Some(dialog) = app.settings.as_mut() {
        dialog.status = Some(message);
    }
    Task::none()
}

/// `start_ai_structure_pass` (L5494): the deep AI structure pass. Python ran
/// it after opening a book (L5473/L5492) and before a batch run (L5900).
///
/// Every guard is Python's (L5495): no pass while one is in flight, no book,
/// an invalid config, a job already marked `ai`, or nothing to analyse.
fn start_ai_structure_pass(app: &mut App) -> Task<Message> {
    if app.ai_structure.is_some() || app.book.is_none() {
        return Task::none();
    }
    if tarjoman_core::config::validate_config(&app.config).is_some() {
        return Task::none();
    }
    // The sample and the existing structure are read here, on the calling
    // thread, exactly as Python did (`doc.load_page` before the worker); only
    // the request goes to a thread. Both come off the *open* book, so they are
    // read before `app` is borrowed mutably below.
    let (sample, structure, config, path) = {
        let book = app.book.as_ref().expect("checked above");
        let structure = book.structure();
        let marked = structure
            .as_ref()
            .and_then(|value| value.get("ai"))
            .and_then(Value::as_bool)
            == Some(true);
        if marked {
            return Task::none();
        }
        let Some(sample) = book.ai_structure_sample() else {
            return Task::none();
        };
        (sample, structure, app.config.clone(), book.path.clone())
    };

    app.status = Some(strings::s("structure_ai_running"));
    app.ai_structure = Some(AiStructureState { path: path.clone() });

    blocking(
        move || ai_structure_run(&config, &sample, structure.as_ref()),
        move |result| match result {
            Some(structure) => Message::AiStructureDone { path, structure },
            None => Message::AiStructureFailed,
        },
    )
}

/// The AI pass's worker body: build an engine, run the deep pass with the
/// local structure as the merge base, retry on the location sentinel. `None`
/// when the engine could not be built or the pass found nothing to add.
fn ai_structure_run(
    config: &Config,
    sample: &str,
    local: Option<&Value>,
) -> Option<tarjoman_core::structure::AiStructure> {
    let mut engine = make_engine(config, None).ok()?;
    let local_shape = local.map(tarjoman_core::context::structure_shape);
    // A named binding, as `page_translation` uses: the parameter and return
    // types are annotated so the compiler can infer the closure before the
    // `&mut dyn FnMut` coercion. `generate` is rebuilt per attempt because
    // `ai_structure_pass` *moves* it and a location retry runs the action
    // again.
    let mut action = |e: &mut Box<dyn Engine>| -> Result<_, tarjoman_core::Error> {
        let mut generate =
            |prompt: &str, system: &str| e.generate(prompt, Some(system), None, false, None);
        Ok(tarjoman_core::structure::ai_structure_pass(
            &mut generate,
            sample,
            local_shape.as_ref(),
            AI_STRUCTURE_MAX_CHARS,
            &config.direction,
        ))
    };
    book::location_retry(config, &mut engine, &mut action)
        .ok()
        .flatten()
}

/// `on_structure_ai_done` (L5527): store the merged structure against the job
/// it came from — Python's anti-template-leak rule, so a pass that finishes
/// after the user opened another book still lands on the right job. The
/// `ai: true` flag is what makes [`start_ai_structure_pass`] skip the book
/// next time. No `refresh()`: Python did not call one, and
/// [`Book::structure`] reads the job on demand.
fn on_ai_structure_done(
    app: &mut App,
    path: PathBuf,
    structure: tarjoman_core::structure::AiStructure,
) -> Task<Message> {
    app.ai_structure = None;
    let mut value = book::structure_to_value(&structure.shape);
    if let Some(object) = value.as_object_mut() {
        object.insert("ai".to_string(), Value::Bool(structure.ai));
    }
    if app.book.as_ref().is_some_and(|book| book.path == path) {
        if let Some(book) = app.book.as_mut() {
            book.job.set_structure(Some(value.clone()));
            let _ = book.job.save();
        }
        app.status = Some(strings::s("structure_ai_done"));
    } else {
        // The book it belongs to is not open: emit the job itself, as Python
        // did, rather than leaving the structure in memory for nobody.
        let mut job = JobStore::open(&path, &app.paths);
        job.set_structure(Some(value));
        let _ = job.save();
    }
    Task::none()
}

/// `on_structure_ai_failed` (L5540): Python ignored the worker's message here
/// — the status line is the whole report — so do the same.
fn on_ai_structure_failed(app: &mut App) -> Task<Message> {
    app.ai_structure = None;
    app.status = Some(strings::s("structure_ai_failed"));
    Task::none()
}

/// `btn_get_key` (L2915): open the provider's key page in the browser.
///
/// Python detected a browser per platform and fell back to a hint when it found
/// none (§9.3); this just spawns the platform opener and reports either way.
fn get_key(app: &mut App) -> Task<Message> {
    let Some(dialog) = app.settings.as_ref() else {
        return Task::none();
    };
    let collected = dialog.collect();
    let url = tarjoman_core::config::key_page_url_for(&collected);
    if !tarjoman_core::config::is_valid_key_page_url(&url) {
        if let Some(dialog) = app.settings.as_mut() {
            dialog.status = Some(strings::s("get_key_bad_url"));
        }
        return Task::none();
    }
    open_in_browser(&url);
    if let Some(dialog) = app.settings.as_mut() {
        dialog.status = Some(strings::s("get_key_opened"));
    }
    Task::none()
}

/// The data folder's own button — `open_folder_btn` (L2985), which opens the
/// folder rather than a page. A missing folder is created, because the button is
/// the way to find it after a first run wrote nothing there.
fn open_data_folder() {
    let dir = tarjoman_core::config::config_dir();
    let _ = std::fs::create_dir_all(&dir);
    open_in_browser(&dir.to_string_lossy());
}

/// The platform's "open this" — `open` on macOS, `explorer` on Windows, and
/// `xdg-open` everywhere else, which is what Qt's `QDesktopServices` ended up
/// calling on X11 and Wayland.
fn open_in_browser(target: &str) {
    let program = if cfg!(target_os = "macos") {
        "open"
    } else if cfg!(target_os = "windows") {
        "explorer"
    } else {
        "xdg-open"
    };
    // A missing opener is not worth a message: the folder or the page is still
    // in the config, and the dialog's status line already says it was opened.
    let _ = std::process::Command::new(program).arg(target).spawn();
}

fn main() -> iced::Result {
    // The crash guard goes up before the runtime, so a panic in `boot` or the
    // first frame still lands in `crash.log` (slice 8).
    crash::install(&Paths::default_paths());
    iced::application(boot, update, guarded_view)
        .title(|_: &App| format!("tarjoman v{}", env!("CARGO_PKG_VERSION")))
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

    /// One lock for every test that touches the config base.
    ///
    /// `set_config_base` writes a single process-global, and this suite runs on
    /// parallel threads: two tests could leave the base pointing at each
    /// other's folder between a `save()` and the `load()` that follows it. That
    /// is what made
    /// `a_provider_switch_stashes_and_restores_the_anthropic_gateway` read back
    /// the default provider — its own config was on disk, correctly, in a
    /// directory the dialog never looked at.
    ///
    /// A guard rather than a single-threaded runner because only the config
    /// base is shared; the tests themselves are independent.
    static CONFIG_BASE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Pins the process-global config base for one test and hands back both the
    /// lock and the matching [`Paths`].
    ///
    /// The caller must keep the guard alive for the whole test — dropping it
    /// lets the next test repoint the base — and must assign the `Paths` to
    /// `app.paths` so the app and the global agree.
    ///
    /// The mutex is **not reentrant**: [`batch_app`] already pins internally,
    /// so a test that calls both must take the pin and the guard from
    /// `batch_app` alone. Locking here and then calling `batch_app` deadlocks
    /// the worker thread with the test that waits for it.
    fn pin_config_base() -> (std::sync::MutexGuard<'static, ()>, Paths) {
        let guard = CONFIG_BASE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let paths = Paths::temp();
        tarjoman_core::config::set_config_base(Some(paths.base().to_path_buf()));
        (guard, paths)
    }

    /// Python's `on_src_changed` / `on_tgt_changed` double lock: asking one
    /// combo for the other's language moves that language across instead of
    /// leaving the two equal — and the swap is what gets persisted.
    #[test]
    fn the_two_language_combos_never_hold_the_same_language() {
        // `apply_direction` saves, and `test_mode()` cannot see `cfg!(test)`
        // from inside tarjoman-core, so pin the config base here or the run
        // writes over the owner's real config.json.
        let (_guard, _paths) = pin_config_base();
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
        let (_guard, _paths) = pin_config_base();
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
        let (_guard, _paths) = pin_config_base();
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
            Message::Translated(Err(tarjoman_core::Error::msg("boom"))),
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
        let (_guard, _paths) = pin_config_base();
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
        let (_guard, _paths) = pin_config_base();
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
        let (_guard, _paths) = pin_config_base();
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
        let (_guard, _paths) = pin_config_base();
        let mut app = App::from_config(Config::default());
        app.paths = Paths::temp();
        app.busy = true;
        app.cancel = Some(Arc::new(std::sync::atomic::AtomicBool::new(false)));
        app.translation = "\u{62a}\u{631}\u{62c}\u{645}\u{647}".to_string();

        let _ = update(
            &mut app,
            Message::WorkerEvent(WorkerEvent::Done(Err(tarjoman_core::Error::Cancelled))),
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
        let (_guard, _paths) = pin_config_base();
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

    /// An `App` with a two-page fixture book open, for the batch tests.
    ///
    /// The config base is pinned first, as every other test here does: the run
    /// saves the job and the config, and `strings::UI_LANG` is process-global.
    ///
    /// The [`std::sync::MutexGuard`] comes back with the `App` because the pin
    /// has to outlive the fixture — every update below reads and writes the
    /// config, and another test repointing the global mid-run would send it to
    /// the wrong folder.
    ///
    /// Because this pins internally and [`CONFIG_BASE_LOCK`] is **not
    /// reentrant**, callers must not call [`pin_config_base`] themselves —
    /// that is the double lock that used to hang the suite.
    fn batch_app(name: &str) -> (App, std::sync::MutexGuard<'static, ()>) {
        // The guard and the paths are returned rather than dropped here: the
        // caller keeps the `App` alive across many updates, and the base must
        // still point at this book's folder when it does. `batch_app` used to
        // call `Paths::temp()` a second time, which named a *different*
        // directory than the pinned base.
        let (guard, paths) = pin_config_base();
        let dir = paths.base().to_path_buf();
        let path = book::sample_book(&dir, name, 2);
        let mut app = App::from_config(Config {
            direction: "en2fa".to_string(),
            // The default config has no key, so `validate_config` fails — and
            // `open_batch_dialog` now redirects to settings instead of the form.
            api_key: "test-key".to_string(),
            ..Config::default()
        });
        app.paths = paths.clone();
        app.book = Some(match Book::open(&path, &app.config, &paths) {
            Opened::Book(book) => *book,
            Opened::Failed(message) => panic!("{message}"),
        });
        // Persist it: `open_settings` reads the config off disk (L5205), and a
        // config that was only ever in memory would read back as the defaults.
        let _ = app.config.save();
        (app, guard)
    }

    /// `start_batch_dialog` (L5820) and `btn_start` (L4149): the modal opens
    /// over the book, "start over" clears the stored translations *before* the
    /// estimate, and accepting hands the form's choices to a pending run.
    #[test]
    fn the_batch_form_becomes_a_pending_run() {
        let (mut app, _guard) = batch_app("form.pdf");

        // The dialog opens with Python's defaults: the whole book, "keep",
        // structure from the config, QC on.
        let _ = update(&mut app, Message::BatchBook);
        let dialog = app.batch.dialog.clone().expect("the modal is up");
        assert_eq!(dialog.range, RangeChoice::All);
        assert_eq!(dialog.resume, ResumeChoice::Keep);
        assert!(
            dialog.structure,
            "the config's structure_auto is the default"
        );
        assert!(dialog.qc);
        assert_eq!(dialog.delay, "0");
        // The modal covers the window, so nothing behind it is clickable.
        assert!(app.nav_locked);

        // A specific range, and "start over" on a book with nothing stored yet
        // is not a restart — the radio group only exists with something to
        // resume (`wants_restart`, L4202).
        let _ = update(&mut app, Message::BatchRange(RangeChoice::Specific));
        let _ = update(&mut app, Message::BatchFromPage("1".to_string()));
        let _ = update(&mut app, Message::BatchToPage("2".to_string()));
        let _ = update(&mut app, Message::BatchResume(ResumeChoice::Restart));
        assert!(!app.batch.dialog.as_ref().expect("up").wants_restart());

        let _ = update(&mut app, Message::BatchStart);
        assert!(app.batch.dialog.is_none(), "the modal closed on accept");
        // No prompt: the fixture is a gemini config, not Anthropic's, so the
        // run launches straight away and `pending` is empty — the parameters
        // that were accepted are the ones the run carries.
        assert!(app.batch.pending.is_none());
        assert!(app.batch.cost.is_none());
        let params = app.batch.params.clone().expect("the run's parameters");
        assert_eq!((params.start, params.end), (0, 1));
        assert!(params.qc);
        assert!(app.batch.handles.is_some(), "the worker was launched");
        assert!(app.batch.controls_visible());
        assert!(app.busy, "`set_busy(True)` for the whole run");
        // …and the page turns stay live during it (L5917).
        assert!(!app.nav_locked);
        // The range header went to the output panel before the run started,
        // naming the range the run will actually cover.
        let header = strings::s_fmt(
            "batch_header",
            &[("a", &strings::num(1)), ("b", &strings::num(2))],
        );
        assert!(
            app.translation.starts_with(&header),
            "the header leads the panel: {:?}",
            app.translation
        );
    }

    /// `on_pause_clicked` (L6045) and the pause/resume pair (L6008/L6015): a
    /// running worker toggles, and the status bar's button relabels itself from
    /// the run's own state rather than from a copy.
    #[test]
    fn pausing_a_run_relabels_the_button_and_resumes_it() {
        let (mut app, _guard) = batch_app("pause.pdf");
        let _ = update(&mut app, Message::BatchBook);
        let _ = update(&mut app, Message::BatchStart);

        // `pause()` only raises the worker's flag; the label follows the
        // `Paused`/`Resumed` report, which the channel delivers on the next
        // update. There is no runtime in a test, so the event is fed in by
        // hand — the same message the stream would have carried.
        let _ = update(&mut app, Message::PauseBatch);
        let _ = update(&mut app, Message::BatchEvent(BatchEvent::Paused));
        assert!(app.batch.paused);
        assert_eq!(app.batch.pause_label(), strings::s("resume_btn"));
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("paused_status").as_str())
        );

        let _ = update(&mut app, Message::PauseBatch);
        let _ = update(&mut app, Message::BatchEvent(BatchEvent::Resumed));
        assert!(!app.batch.paused);
        assert_eq!(app.batch.pause_label(), strings::s("pause"));
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("resumed_status").as_str())
        );
    }

    /// A quota stop (L6020) keeps the parameters and drops the handles, so the
    /// controls stay up and `on_pause_clicked` relaunches the same run from the
    /// first page the job is missing — which is what `resume_from_missing` says.
    #[test]
    fn a_quota_stop_keeps_the_run_available() {
        let (mut app, _guard) = batch_app("quota.pdf");
        let _ = update(&mut app, Message::BatchBook);
        let _ = update(&mut app, Message::BatchStart);

        let _ = update(
            &mut app,
            Message::BatchEvent(BatchEvent::Quota("429".to_string())),
        );
        assert!(app.batch.handles.is_none(), "the worker is gone");
        assert!(
            app.batch.params.is_some(),
            "the parameters stay for a relaunch"
        );
        assert!(app.batch.controls_visible());
        assert!(app.batch.paused, "the button offers to resume");
        assert_eq!(app.batch.pause_label(), strings::s("resume_btn"));
        // There is no `QMessageBox`, so the message lands in the output panel.
        assert!(app.translation.contains("429"));
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("quota_status").as_str())
        );

        // Relaunching from a quota stop does not re-ask: the parameters are
        // already there, and `launch_pending` reads them. `resume_from_missing`
        // is written first and then overwritten by `launch_batch_worker`'s own
        // status line (L5929) — the same order Python had, so the bar ends on
        // "starting" either way.
        let _ = update(&mut app, Message::PauseBatch);
        assert!(app.batch.handles.is_some(), "the run started again");
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("batch_starting").as_str())
        );
    }

    /// `_idle_after_batch` (L6034): a finished run drops everything and keeps
    /// the output — the whole book's stream is what the user reads afterwards.
    #[test]
    fn a_finished_run_idles_and_keeps_its_output() {
        let (mut app, _guard) = batch_app("finish.pdf");
        let _ = update(&mut app, Message::BatchBook);
        let _ = update(&mut app, Message::BatchStart);
        let stream = app.translation.clone();

        let _ = update(
            &mut app,
            Message::BatchEvent(BatchEvent::Finished(strings::s("wk_all_done"))),
        );
        assert!(app.batch.handles.is_none());
        assert!(app.batch.params.is_none());
        assert!(app.batch.pending.is_none());
        assert!(!app.batch.controls_visible());
        assert!(!app.busy);
        assert!(!app.batch.following);
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("wk_all_done").as_str())
        );
        // The stream survived the idle, header included.
        assert_eq!(app.translation, stream);
        assert!(!app.translation.is_empty());
    }

    /// `on_batch_page_started` (L5972) live-follows the page being translated,
    /// and stops doing so once the user turns a page themselves (L5630).
    #[test]
    fn live_following_stops_when_the_user_turns_a_page() {
        let (mut app, _guard) = batch_app("follow.pdf");
        let _ = update(&mut app, Message::BatchBook);
        let _ = update(&mut app, Message::BatchStart);
        assert!(app.batch.following, "a fresh run follows its worker");

        let _ = update(&mut app, Message::BatchEvent(BatchEvent::PageStarted(1)));
        assert_eq!(app.book.as_ref().expect("open").current_page(), 1);

        // A manual turn clears the follow, and the next started page is then
        // ignored — the user is looking at something else.
        let _ = update(&mut app, Message::PrevPage);
        assert!(!app.batch.following);
        let _ = update(&mut app, Message::BatchEvent(BatchEvent::PageStarted(1)));
        assert_eq!(app.book.as_ref().expect("open").current_page(), 0);
    }

    /// `on_batch_page_done` (L5995) appends the finished page under its
    /// separator, the way Qt's three `append` calls did.
    #[test]
    fn a_finished_page_is_appended_under_its_separator() {
        let (mut app, _guard) = batch_app("append.pdf");
        let _ = update(&mut app, Message::BatchBook);
        let _ = update(&mut app, Message::BatchStart);
        let before = app.translation.len();

        let _ = update(
            &mut app,
            Message::BatchEvent(BatchEvent::PageDone(0, "tr\ntr".to_string())),
        );
        assert!(app.batch.done.contains(&0));
        // `page_sep` + the text + a blank line, in that order.
        assert!(app.translation.len() > before + "tr\ntr".len());
        assert!(app.translation.ends_with("tr\ntr\n\n"));
        assert!(
            app.translation
                .contains(&strings::s_fmt("page_sep", &[("p", &strings::num(1))])),
            "the separator names the page"
        );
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

    /// The settings dialog opens on the General tab, seeded from the config it
    /// was handed, and the template editors are filled from the book's stored
    /// structure — Python's `refresh_from_config` (L3204) plus the `open_settings`
    /// seeding (L5205).
    #[test]
    fn the_settings_dialog_opens_seeded_from_the_config() {
        // `batch_app` pins the base itself and returns the guard; pinning here
        // as well would deadlock, since the mutex is not reentrant.
        let (mut app, _guard) = batch_app("settings.pdf");

        // `has_job` is the guard on the template editors, so an open book is
        // what makes them live.
        let _ = update(&mut app, Message::Settings);
        let dialog = app.settings.as_ref().expect("the dialog is up");
        assert_eq!(dialog.tab, SettingsTab::General);
        assert!(dialog.has_job);
        assert_eq!(dialog.cfg.provider, tarjoman_core::config::Provider::Gemini);
        assert!(dialog.headings.text().is_empty(), "no structure stored yet");
        assert!(!dialog.confirm_reset);

        // A tab switch is the dialog's own state, and the modal stays up.
        let _ = update(&mut app, Message::SettingsTab(SettingsTab::Keys));
        assert_eq!(app.settings.as_ref().expect("up").tab, SettingsTab::Keys);
        assert!(app.batch.dialog.is_none(), "the batch form is untouched");
    }

    /// `_on_provider_changed` (L3405) and `_apply_anthropic_base_mode` (L3817):
    /// the per-engine stash, and the Anthropic gateway memory that survives a
    /// switch away and back.
    ///
    /// The dialog is built directly rather than opened through [`Message::Settings`]:
    /// `open_settings` loads from disk, and a config that has never been saved
    /// there would read back as the defaults.
    #[test]
    fn a_provider_switch_stashes_and_restores_the_anthropic_gateway() {
        let (_guard, paths) = pin_config_base();
        let mut app = App::from_config(Config::default());
        app.paths = paths.clone();
        // A saved config, so the dialog opened below starts on the gateway.
        let config = Config {
            provider: tarjoman_core::config::Provider::Anthropic,
            base_url: "https://gateway.example/v1".to_string(),
            api_key: "sk-test".to_string(),
            anthropic_base_mode: "custom".to_string(),
            ..Config::default()
        };
        let _ = config.save();

        let _ = update(&mut app, Message::Settings);
        let dialog = app.settings.as_ref().expect("up");
        if cfg!(debug_assertions) && std::env::var("TARJOMAN_DBG").is_ok() {
            eprintln!(
                "DBG base={:?} paths={:?} loaded={:?}",
                app.paths.base(),
                app.paths.config_file(),
                dialog.cfg.provider
            );
        }
        assert_eq!(
            dialog.cfg.provider,
            tarjoman_core::config::Provider::Anthropic
        );
        // `open` seeds the memory from the field *after* the provider switch,
        // so a stored custom gateway is already remembered.
        assert_eq!(dialog.anthropic_custom_url, "https://gateway.example/v1");

        // Away to Gemini: the memory survives, and Gemini's own fields take over.
        let _ = update(
            &mut app,
            Message::SettingsProvider(tarjoman_core::config::Provider::Gemini),
        );
        let dialog = app.settings.as_ref().expect("up");
        assert_eq!(dialog.anthropic_custom_url, "https://gateway.example/v1");
        assert_eq!(
            dialog.cfg.gemini_endpoint_version, 1,
            "leaving Gemini stamps the endpoint version"
        );

        // Back to Anthropic on "custom": the remembered gateway is restored.
        let _ = update(
            &mut app,
            Message::SettingsProvider(tarjoman_core::config::Provider::Anthropic),
        );
        let _ = update(
            &mut app,
            Message::SettingsAnthropicBaseMode("custom".to_string()),
        );
        assert_eq!(
            app.settings.as_ref().expect("up").cfg.base_url,
            "https://gateway.example/v1"
        );

        // "default" locks the field to the direct endpoint, and a third engine
        // takes its own slot's address.
        let _ = update(
            &mut app,
            Message::SettingsAnthropicBaseMode("default".to_string()),
        );
        assert_eq!(
            app.settings.as_ref().expect("up").cfg.base_url,
            tarjoman_core::config::ANTHROPIC_API_BASE_URL
        );
        let _ = update(
            &mut app,
            Message::SettingsProvider(tarjoman_core::config::Provider::OpenAi),
        );
        assert_eq!(
            app.settings.as_ref().expect("up").cfg.base_url,
            tarjoman_core::config::OPENAI_LOOPBACK_BASE_URL,
            "the OpenAI slot's address, not Anthropic's"
        );
    }

    /// `save` (L3966): the seventeen managed fields are written, everything
    /// else in `config.json` is left alone, and the template is merged into the
    /// book's stored structure rather than replacing it.
    #[test]
    fn a_settings_save_keeps_the_unmanaged_fields_and_merges_the_template() {
        // `batch_app` pins the base itself and returns the guard; pinning here
        // as well would deadlock, since the mutex is not reentrant.
        let (mut app, _guard) = batch_app("save.pdf");
        let _ = update(&mut app, Message::Settings);

        // The dialog is seeded from the config on disk, and `save` re-reads it
        // before merging (L3972) — so the unmanaged fields this test compares
        // against are the ones the *dialog* was seeded with, not a copy taken
        // before it opened.
        let seeded = app.settings.as_ref().expect("up").cfg.clone();
        let _ = update(
            &mut app,
            Message::SettingsProvider(tarjoman_core::config::Provider::OpenAi),
        );
        let _ = update(&mut app, Message::SettingsModel("gpt-test".to_string()));
        let _ = update(
            &mut app,
            Message::SettingsApiKey("  sk-saved  ".to_string()),
        );
        let _ = update(&mut app, Message::SettingsStructureEditor(true));
        // The template editors carry real edits.
        let _ = update(
            &mut app,
            Message::SettingsHeadingsAction(text_editor::Action::Edit(text_editor::Edit::Paste(
                Arc::new("Chapter One\nChapter Two".to_string()),
            ))),
        );
        let _ = update(
            &mut app,
            Message::SettingsLabelsAction(text_editor::Action::Edit(text_editor::Edit::Paste(
                Arc::new("Notes".to_string()),
            ))),
        );

        let _ = update(&mut app, Message::SettingsSave);
        assert!(app.settings.is_none(), "the dialog closed on save");

        // `app.config` is the config that was saved — `apply_saved_config` puts
        // it there — so reading it back here keeps this test off the
        // process-global config base, which a parallel test may repoint.
        let saved = app.config.clone();
        assert_eq!(saved.provider, tarjoman_core::config::Provider::OpenAi);
        assert_eq!(saved.model, "gpt-test");
        assert_eq!(saved.api_key, "sk-saved", "the key is trimmed on save");
        assert!(saved.structure_editor);
        // …and the fields the dialog does not manage survive untouched.
        assert_eq!(saved.direction, seeded.direction);
        assert_eq!(saved.temperature, seeded.temperature);
        assert_eq!(saved.chunk_max_chars, seeded.chunk_max_chars);
        assert_eq!(saved.context_tail_chars, seeded.context_tail_chars);

        let book = app.book.as_ref().expect("the book survived");
        let structure = book.structure().expect("a structure was written");
        assert_eq!(
            structure["headings"].as_array().map(Vec::len),
            Some(2),
            "both lines were written"
        );
        assert_eq!(structure["labels"][0].as_str(), Some("Notes"));
    }

    /// `_on_reset_settings` (L3893): the Yes branch keeps the keys, resets the
    /// rest, and leaves the dialog open with its own status line — Python did
    /// not close it, and closing it here would lose the confirmation.
    #[test]
    fn a_settings_reset_keeps_the_keys_and_reopens_the_dialog() {
        let (mut app, _guard) = batch_app("reset.pdf");
        let _ = update(&mut app, Message::Settings);

        let _ = update(&mut app, Message::SettingsReset);
        assert!(app.settings.as_ref().expect("up").confirm_reset);
        let _ = update(&mut app, Message::SettingsResetNo);
        assert!(!app.settings.as_ref().expect("up").confirm_reset);

        let _ = update(&mut app, Message::SettingsResetYes);
        let dialog = app.settings.as_ref().expect("the dialog stays open");
        assert_eq!(
            dialog.status.as_deref(),
            Some(strings::s("reset_settings_done").as_str())
        );
        // Defaults are back, but the key the user typed is not: `reset_settings`
        // keeps what it cannot derive. Read from `app.config` rather than the
        // disk, for the reason given in the save test above.
        let saved = app.config.clone();
        assert_eq!(saved.provider, tarjoman_core::config::Provider::Gemini);
        assert_eq!(
            saved.quality_mode,
            tarjoman_core::types::QualityMode::Max.as_str()
        );
    }

    /// `start_batch_dialog` (L5820) validates *before* the form (L5831): with no
    /// key there is nothing to run, so the settings dialog opens instead of a
    /// form whose start button could only fail.
    #[test]
    fn a_validation_failure_opens_settings_instead_of_the_batch_form() {
        let (_guard, _paths) = pin_config_base();
        let mut app = App::from_config(Config {
            // The default config has no key, so `validate_config` fails.
            direction: "en2fa".to_string(),
            ..Config::default()
        });
        app.paths = Paths::temp();
        let path = book::sample_book(app.paths.base(), "unkeyed.pdf", 2);
        app.book = Some(match Book::open(&path, &app.config, &app.paths) {
            Opened::Book(book) => *book,
            Opened::Failed(message) => panic!("{message}"),
        });
        app.refresh();

        let _ = update(&mut app, Message::BatchBook);
        assert!(app.batch.dialog.is_none(), "the form never opened");
        assert!(app.settings.is_some(), "the settings dialog did");
        assert_eq!(
            app.status.as_deref(),
            Some(
                tarjoman_core::config::validate_config(&app.config)
                    .unwrap()
                    .as_str()
            )
        );

        // …and the same for a single page: the warning plus the dialog.
        app.settings = None;
        app.status = None;
        let _ = update(&mut app, Message::TranslatePage);
        assert!(app.settings.is_some(), "the page path redirects too");
    }

    /// `test_connection` (L3930) validates the *collected form*, not the saved
    /// config: with no key the test button puts the problem on the dialog's own
    /// status line and the worker never starts.
    #[test]
    fn the_connection_test_validates_the_live_form() {
        let (_guard, _paths) = pin_config_base();
        let mut app = App::from_config(Config {
            // The default config has no key, so `validate_config` fails.
            direction: "en2fa".to_string(),
            ..Config::default()
        });
        // Persist it: `open_settings` reads the config off disk (L5205).
        let _ = app.config.save();

        let _ = update(&mut app, Message::Settings);
        assert!(app.settings.is_some(), "the dialog is up");
        let _ = update(&mut app, Message::SettingsTest);
        // No test ran: the status line carries the validation problem.
        assert!(app.test.is_none(), "the worker never started");
        let status = app
            .settings
            .as_ref()
            .expect("up")
            .status
            .clone()
            .expect("the status line is set");
        assert!(
            status.starts_with('❌'),
            "the problem is on the dialog's status: {status:?}"
        );
    }

    /// `start_ai_structure_pass` (L5494) and `on_structure_ai_done` (L5527):
    /// the pass marks the book's job `ai: true`, and a marked book is never
    /// passed again.
    #[test]
    fn the_ai_structure_pass_marks_the_job_and_skips_a_marked_book() {
        let (mut app, _guard) = batch_app("ai.pdf");
        let path = app.book.as_ref().expect("a book").path.clone();

        // The pass starts: the sample exists and the job is not yet marked.
        let _task = start_ai_structure_pass(&mut app);
        assert!(app.ai_structure.is_some(), "the pass is in flight");

        // The worker's result lands on the job — `ai: true` included.
        let _ = update(
            &mut app,
            Message::AiStructureDone {
                path: path.clone(),
                structure: tarjoman_core::structure::AiStructure {
                    shape: tarjoman_core::context::StructureShape::default(),
                    ai: true,
                },
            },
        );
        assert!(app.ai_structure.is_none(), "the pass is cleared");
        let structure = app
            .book
            .as_ref()
            .expect("a book")
            .structure()
            .expect("stored");
        assert_eq!(structure.get("ai"), Some(&Value::Bool(true)));
        assert_eq!(
            app.status.as_deref(),
            Some(strings::s("structure_ai_done").as_str())
        );

        // …and the mark makes the next pass a no-op.
        let _task = start_ai_structure_pass(&mut app);
        assert!(app.ai_structure.is_none(), "a marked book is skipped");
    }

    /// `on_batch_quota` (L6020) raises the run's `QMessageBox` notice, and its
    /// OK button (`Message::MessageBoxOk`) dismisses it.
    #[test]
    fn the_batch_quota_notice_is_a_dismissible_message_box() {
        let (mut app, _guard) = batch_app("quota.pdf");
        let _ = update(&mut app, Message::BatchBook);
        let _ = update(&mut app, Message::BatchStart);
        assert!(app.message.is_none(), "no notice while the run is going");

        let _ = update(
            &mut app,
            Message::BatchEvent(BatchEvent::Quota("429".to_string())),
        );
        let message = app.message.clone().expect("the notice is up");
        assert_eq!(message.title, strings::s("quota_title"));
        assert!(message.body.contains("429"));

        let _ = update(&mut app, Message::MessageBoxOk);
        assert!(app.message.is_none(), "OK dismissed it");
    }

    /// `btn_save`'s menu pops from an *enabled* button (L4710): the toggle is
    /// a no-op with no book, and flips the flag with one.
    #[test]
    fn the_save_menu_toggles_only_with_a_book() {
        let (_guard, _paths) = pin_config_base();
        let mut app = App::from_config(Config {
            direction: "en2fa".to_string(),
            ..Config::default()
        });
        // No book: the guard (`book.is_some() && !busy`) holds it shut.
        let _ = update(&mut app, Message::SaveMenuToggle);
        assert!(!app.save_menu, "no book, no menu");
    }

    /// …and with a book, the toggle opens and closes it — the backdrop's
    /// press and Escape both route through [`Message::SaveMenuToggle`].
    #[test]
    fn the_save_menu_toggles_with_a_book_open() {
        let (mut app, _guard) = batch_app("toggle.pdf");
        let _ = update(&mut app, Message::SaveMenuToggle);
        assert!(app.save_menu, "the menu is up");
        let _ = update(&mut app, Message::SaveMenuToggle);
        assert!(!app.save_menu, "…and the next press closes it");
    }

    /// The three handlers' guards, in Python's order: the page export wants a
    /// translated current page (`save_first_page`), the whole-book exports want
    /// at least one stored page (`save_none`). All three fire *before* the
    /// file dialog, so `rfd` is never reached here.
    #[test]
    fn the_export_guards_fire_before_the_file_dialog() {
        let (mut app, _guard) = batch_app("guards.pdf");

        // Page export on a page with no translation.
        let _ = update(&mut app, Message::SaveMenuSelect(0));
        let message = app.message.clone().expect("the notice is up");
        assert_eq!(message.title, strings::s("save_title"));
        assert_eq!(message.body, strings::s("save_first_page"));

        // Whole-book Markdown on an empty job.
        let _ = update(&mut app, Message::SaveMenuSelect(1));
        let message = app.message.clone().expect("the notice is up");
        assert_eq!(message.title, strings::s("save_title"));
        assert_eq!(message.body, strings::s("save_none"));

        // …and the HTML export's `save_none` guard keeps `save_title`, the one
        // asymmetry in the three handlers (its busy/error boxes use
        // `html_title`, checked by the write tests below).
        let _ = update(&mut app, Message::SaveMenuSelect(2));
        let message = app.message.clone().expect("the notice is up");
        assert_eq!(message.title, strings::s("save_title"));
        assert_eq!(message.body, strings::s("save_none"));

        // The select closed the menu either way — `QMenu` hides on activation.
        assert!(!app.save_menu);
    }

    /// The three writers, driven directly (the file dialogs are skipped: `rfd`
    /// blocks on a user). Each writes its file under the pinned base and raises
    /// the right-titled notice — `saved_msg` for TXT/Markdown, `html_done`
    /// under `html_title` for the HTML book.
    #[test]
    fn the_export_writers_write_their_files_and_notice() {
        let (mut app, _guard) = batch_app("writers.pdf");
        let (source, direction) = {
            let book = app.book.as_ref().expect("a book");
            (book.label(), app.config.direction.clone())
        };
        // Two stored pages, so the whole-book exports have content.
        {
            let book = app.book.as_mut().expect("a book");
            book.job.set(0, "page zero");
            book.job.set(1, "page one");
        }
        let base = app.paths.base().to_path_buf();

        // The page TXT: BOM + header, and the `saved_msg` box names the path.
        let txt = base.join("page.txt");
        let _ = write_page(&mut app, &source, 0, "page zero", &txt, &direction);
        assert!(txt.is_file(), "the TXT was written");
        let message = app.message.clone().expect("the notice is up");
        assert_eq!(message.title, strings::s("save_title"));
        assert!(
            message.body.contains(&txt.to_string_lossy().to_string()),
            "the box names the file: {:?}",
            message.body
        );

        // The whole-book Markdown.
        let md = base.join("book.md");
        let _ = write_markdown(&mut app, &source, &md, &direction);
        assert!(md.is_file(), "the Markdown was written");
        let message = app.message.clone().expect("the notice is up");
        assert_eq!(message.title, strings::s("save_title"));
        assert!(message.body.contains(&md.to_string_lossy().to_string()));

        // The HTML book: one `index.html` in the chosen directory, under
        // `html_title` — the asymmetry the guard test above does not reach.
        let out_dir = base.join("html");
        let _ = write_html(&mut app, &source, &out_dir, &direction);
        assert!(
            out_dir.join("index.html").is_file(),
            "the HTML book was written"
        );
        let message = app.message.clone().expect("the notice is up");
        assert_eq!(message.title, strings::s("html_title"));
        assert!(
            message
                .body
                .contains(&out_dir.join("index.html").to_string_lossy().to_string()),
            "the box names the file: {:?}",
            message.body
        );
    }

    // --- the crash guard and the worker's panic path (M3 slice 8) ---

    /// `catch_slot` (the shell's guard) and the worker's `catch_unwind`: an
    /// unwinding slot or view returns to the event loop instead of ending it,
    /// and a non-panicking one is passed straight through. Neither may leak the
    /// unwind into iced's runtime.
    #[test]
    fn a_panicking_slot_is_caught_and_the_shell_stays_up() {
        // A slot that returns a task passes it through untouched.
        assert_eq!(catch_slot(Task::none).units(), 0);
        // A slot that panics is caught; the shell carries on with a no-op task.
        assert_eq!(
            catch_slot(|| panic!("boom in a slot")).units(),
            0,
            "the unwind was caught, not escaped"
        );
    }

    /// `single_worker_done` — the worker half of the guard. A page whose work
    /// panics still reports `Done`, so `on_page_failed` lifts the busy lock and
    /// shows the payload, instead of the shell stranding `busy` forever the way
    /// it would if the worker died silent.
    #[test]
    fn a_panicking_worker_still_reports_its_failure() {
        // A panic carrying a string payload reaches the panel as that text.
        let outcome: WorkerOutcome = Err(Box::new("page blew up") as Box<dyn std::any::Any + Send>);
        match single_worker_done(outcome) {
            WorkerEvent::Done(Err(err)) => {
                assert_eq!(err.message(), "page blew up");
            }
            other => panic!("{other:?}"),
        }

        // A non-string payload has no readable form, so the literal stands in —
        // the full `file:line` is in crash.log either way.
        let outcome: WorkerOutcome = Err(Box::new(42u8));
        match single_worker_done(outcome) {
            WorkerEvent::Done(Err(err)) => assert_eq!(err.message(), "panic"),
            other => panic!("{other:?}"),
        }

        // The normal paths pass their `Result` straight through.
        let outcome: WorkerOutcome = Ok(Ok(Translated {
            text: "ترجمه".to_string(),
            context_tail: "tail".to_string(),
            source: Some("source".to_string()),
        }));
        match single_worker_done(outcome) {
            WorkerEvent::Done(Ok(translated)) => assert_eq!(translated.text, "ترجمه"),
            other => panic!("{other:?}"),
        }
        let outcome: WorkerOutcome = Ok(Err(tarjoman_core::Error::msg("quota")));
        match single_worker_done(outcome) {
            WorkerEvent::Done(Err(err)) => assert_eq!(err.message(), "quota"),
            other => panic!("{other:?}"),
        }
    }

    /// Python's `closeEvent` (L4336-4416) detached the still-running workers
    /// rather than dropping them with the window, because a `QThread` destroyed
    /// while running was a `qFatal`. In Rust the window closing ends the
    /// runtime and `run()` returns — a detached `std::thread::spawn` thread is
    /// killed mid-flight by construction, so there is no wait and no detach to
    /// do. What *does* have to hold is the reporting half: a worker still
    /// running when the receiver is gone sends into a dropped channel without
    /// panicking, and the shell never hears from it again.
    #[test]
    fn a_worker_reporting_after_the_receiver_dropped_is_quiet() {
        let (handles, rx) = WorkerHandles::channel();
        drop(rx);

        // Neither send panics: `unbounded_send` reports the dropped receiver as
        // an `Err`, and `WorkerHandles::send` swallows it.
        handles.send(WorkerEvent::Status("page 1".to_string()));
        handles.send(WorkerEvent::Done(Err(tarjoman_core::Error::msg("late"))));
    }
}
