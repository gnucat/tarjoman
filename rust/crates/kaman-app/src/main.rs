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
//! Not here yet, by design: opening and parsing a book (slice 2), the
//! settings dialog that owns `ui_lang` and the theme pickers (slice 5), and
//! the workers plus status/progress bars (slice 3).

mod strings;
mod view;

use kaman_core::config::{Config, Theme as ConfigTheme};
use kaman_core::types::Lang;

use iced::{theme, Task, Theme};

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
/// lives here; the document itself arrives with slice 2.
pub struct App {
    pub config: Config,
    /// Source/target language codes — the same pair `Config::direction`
    /// encodes. Python keeps them in sync through the combos; so do we.
    pub src_lang: String,
    pub tgt_lang: String,
    /// The OS colour scheme, tracked so `ConfigTheme::System` can follow it.
    pub system_mode: theme::Mode,
    /// Python's `view_source`: show the extracted text instead of the page
    /// image. Disabled until a book is open.
    pub view_source: bool,
    /// Python's `chk_reviewed` for the current page.
    pub reviewed: bool,
    /// `lbl_file`: `None` renders `s("no_file")`.
    pub file_name: Option<String>,
    /// `lbl_stats` — empty until a translation runs (slice 3).
    pub stats: String,
}

#[derive(Debug, Clone)]
pub enum Message {
    OpenBook,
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
            src_lang: src,
            tgt_lang: tgt,
            system_mode: theme::Mode::None,
            view_source: false,
            reviewed: false,
            file_name: None,
            stats: String::new(),
        }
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
}

fn boot() -> (App, Task<Message>) {
    let config = Config::load();
    strings::set_ui_lang(config.ui_lang);
    kaman_core::i18n::set_language(config.ui_lang);
    let app = App::from_config(config);
    let task = match app.config.theme {
        ConfigTheme::System => iced::system::theme().map(Message::SystemTheme),
        _ => Task::none(),
    };
    (app, task)
}

/// Python's `_apply_direction`, minus the job switch and page refresh — there
/// is no job or document until slice 3.
fn apply_direction(app: &mut App) {
    let direction = format!("{}2{}", app.src_lang, app.tgt_lang);
    if app.config.direction != direction {
        app.config.direction = direction;
        let _ = app.config.save();
    }
}

fn update(app: &mut App, message: Message) {
    match message {
        Message::OpenBook => {
            // rfd's native dialog on all three platforms. Parsing the book is
            // slice 2, so for now only the header label changes.
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("PDF", &["pdf"])
                .pick_file()
            {
                app.file_name = Some(
                    path.file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.to_string_lossy().into_owned()),
                );
            }
        }
        Message::Settings => {}
        Message::SystemTheme(mode) => app.system_mode = mode,
        Message::SrcLang(lang) => {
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
        }
        Message::TgtLang(lang) => {
            let tgt = lang.code().to_string();
            // …and the mirror of it, `on_tgt_changed`.
            if tgt == app.src_lang {
                app.src_lang = std::mem::replace(&mut app.tgt_lang, tgt);
            } else {
                app.tgt_lang = tgt;
            }
            apply_direction(app);
        }
        Message::ViewSource => app.view_source = !app.view_source,
        Message::Reviewed(reviewed) => app.reviewed = reviewed,
    }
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
        update(&mut app, Message::SrcLang(LangCode("fa".to_string())));
        assert_eq!(pair(&app), ("fa", "en"));
        assert_eq!(app.config.direction, "fa2en");

        // …and the mirror of it, `on_tgt_changed`.
        update(&mut app, Message::TgtLang(LangCode("fa".to_string())));
        assert_eq!(pair(&app), ("en", "fa"));
        assert_eq!(app.config.direction, "en2fa");

        // An ordinary change on either side simply sets it.
        update(&mut app, Message::TgtLang(LangCode("ar".to_string())));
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
}
