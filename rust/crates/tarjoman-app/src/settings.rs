//! The settings dialog — `SettingsDialog` (L2640) here, the port of
//! `translator_app_v3.py`'s four-tab settings window.
//!
//! Python had four tabs; the Rust port has three. The fourth — *connection* —
//! drove the Aether tunnel subsystem, which §1.2 of the rebuild plan drops:
//! without the tunnel there is nothing for that tab to configure, so its job
//! (open the key page in a browser) moves onto the keys tab as a button.
//!
//! ## Provider switching is state, not a widget callback
//!
//! `_on_provider_changed` (L3405) stashes the typed values into the outgoing
//! engine's profile, reloads the incoming engine's, and re-labels every field.
//! iced's `pick_list` hands the selection back as a [`Message`], so the stash /
//! reload lives in [`SettingsDialog::set_provider`] and the view only draws the
//! current [`Config`]. The Anthropic *base-mode* memory (a custom gateway the
//! user typed, kept across a switch to "default" and back) is
//! [`SettingsDialog::anthropic_custom_url`], re-seeded on every switch to
//! Anthropic exactly where Python re-seeded it.
//!
//! ## The structure editor is a `text_editor`, gated on a job
//!
//! `headings_label`/`labels_label` are [`TextEditor`]s (L3070-3104), enabled
//! only when a book is open (`job` in Python). Without an `on_action` a 0.14
//! `TextEditor` is inert, so the lock is "attach the callback only when there
//! is a job" — the same `setEnabled(False)` contract, read from
//! [`SettingsDialog::has_job`].

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use crate::strings::s;
use crate::{App, Message};
use serde_json::Value;
use tarjoman_core::config::{self, Config, Provider, Theme as ConfigTheme, ANTHROPIC_API_BASE_URL};
use tarjoman_core::types::{Lang, QualityMode};

use iced::widget::text_editor::Content as EditorContent;
use iced::widget::tooltip::Position as TooltipPosition;
use iced::widget::{
    button, checkbox, column, container, pick_list, row, scrollable, space, text, text_input,
    tooltip, Row, TextEditor,
};
use iced::{Background, Border, Color, Element, Length, Padding, Theme};

/// Which tab of the settings window is showing — `QTabWidget`'s index, minus
/// the dropped connection tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsTab {
    /// `settings_tab_general` — engine, quality, structure.
    #[default]
    General,
    /// `settings_tab_keys` — the API key and the service address.
    Keys,
    /// `settings_tab_advanced` — appearance, advanced connection, data.
    Advanced,
}

/// `SettingsDialog.__init__`'s state (L2640) — the form, before it is saved.
///
/// [`Config`] carries the engine fields; the rest is dialog-only state: which
/// tab is up, whether the key is masked, the transient status line, the reset
/// confirmation, the collapsed/expanded advanced groups, and the two template
/// editors.
#[derive(Debug, Clone)]
pub struct SettingsDialog {
    pub tab: SettingsTab,
    /// The live configuration the fields edit. `_collect` (L3842) trims and
    /// syncs it on save; the provider switch stashes into it on every change.
    pub cfg: Config,
    /// `show_key` (L2903) — the key field's password echo toggle.
    pub show_key: bool,
    /// `lbl_status` (L3160): the dialog's own status line, between the scroll
    /// area and the buttons. Distinct from the shell's status bar.
    pub status: Option<String>,
    /// The "reset to defaults?" question (L3893) — a `QMessageBox.question`
    /// stand-in, drawn inside the dialog rather than as a second modal.
    pub confirm_reset: bool,
    /// The three advanced groups' open/closed state — appearance, advanced
    /// connection, data. All start closed, the way `_AdvGroupHeader` did.
    pub groups: [bool; 3],
    /// `txt_headings` / `txt_labels` (L3084/L3093) — the template editors.
    pub headings: EditorContent,
    pub labels: EditorContent,
    /// Whether a book is open: the editors are enabled only then (L3102).
    pub has_job: bool,
    /// `_anthropic_custom_url` (L3440) — the custom Anthropic gateway, kept
    /// across a switch to "default" and back so neither is lost.
    pub anthropic_custom_url: String,
    /// `lbl_data_dir` (L2975) — the config folder, shown read-only.
    pub data_dir: PathBuf,
}

// --------------------------------------------------------------------------
// Pick-list option newtypes
// --------------------------------------------------------------------------
//
// iced renders a `pick_list` option with `ToString` and hands the *option*
// back when it is selected, so each option is a newtype that draws as a
// localized label and carries the raw value the messages need. The messages
// carry the raw types ([`Provider`], [`ConfigTheme`], …), never these.

/// A translation engine — `combo_provider` (L2727).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderChoice(pub Provider);

impl ProviderChoice {
    pub const ALL: [Self; 3] = [
        ProviderChoice(Provider::Gemini),
        ProviderChoice(Provider::OpenAi),
        ProviderChoice(Provider::Anthropic),
    ];

    pub fn provider(self) -> Provider {
        self.0
    }
}

impl std::fmt::Display for ProviderChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let key = match self.0 {
            Provider::Gemini => "provider_gemini",
            Provider::OpenAi => "provider_openai",
            Provider::Anthropic => "provider_anthropic",
        };
        f.write_str(&s(key))
    }
}

/// The window theme — `combo_theme` (L2990).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemeChoice(pub ConfigTheme);

impl ThemeChoice {
    pub const ALL: [Self; 3] = [
        ThemeChoice(ConfigTheme::System),
        ThemeChoice(ConfigTheme::Dark),
        ThemeChoice(ConfigTheme::Light),
    ];

    pub fn theme(self) -> ConfigTheme {
        self.0
    }
}

impl std::fmt::Display for ThemeChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let key = match self.0 {
            ConfigTheme::System => "theme_system",
            ConfigTheme::Dark => "theme_dark",
            ConfigTheme::Light => "theme_light",
        };
        f.write_str(&s(key))
    }
}

/// The interface language — `combo_ui_lang` (L3005). The names are native
/// literals (L2997-3003), never translated: a language is named in itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiLangChoice(pub Lang);

impl UiLangChoice {
    pub const ALL: [Self; 3] = [
        UiLangChoice(Lang::Fa),
        UiLangChoice(Lang::En),
        UiLangChoice(Lang::Ar),
    ];

    pub fn lang(self) -> Lang {
        self.0
    }
}

impl std::fmt::Display for UiLangChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self.0 {
            Lang::Fa => "فارسی",
            Lang::En => "English",
            Lang::Ar => "العربية",
        })
    }
}

/// The translation quality mode — `combo_quality` (L3033).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QualityChoice(pub QualityMode);

impl QualityChoice {
    pub const ALL: [Self; 2] = [
        QualityChoice(QualityMode::Max),
        QualityChoice(QualityMode::Fast),
    ];

    pub fn quality(self) -> QualityMode {
        self.0
    }
}

impl std::fmt::Display for QualityChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let key = match self.0 {
            QualityMode::Max => "quality_max",
            QualityMode::Fast => "quality_fast",
        };
        f.write_str(&s(key))
    }
}

/// The Anthropic base-URL mode — `combo_anthropic_base` (L2758). The option
/// carries the raw mode (`"default"` / `"custom"`) and draws as its localized
/// label, so the selection compares against [`Config::anthropic_base_mode`]
/// and the message carries the mode string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnthropicBaseChoice(pub String);

impl AnthropicBaseChoice {
    /// A function, not a const: the labels are localized at runtime, and
    /// `String` is not `const`.
    pub fn all() -> [Self; 2] {
        [
            AnthropicBaseChoice("default".to_string()),
            AnthropicBaseChoice("custom".to_string()),
        ]
    }
}

impl std::fmt::Display for AnthropicBaseChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let key = if self.0 == "custom" {
            "anthropic_base_custom"
        } else {
            "anthropic_base_default"
        };
        f.write_str(&s(key))
    }
}

// --------------------------------------------------------------------------
// The dialog
// --------------------------------------------------------------------------

impl SettingsDialog {
    /// `open_settings` (L5205) → `refresh_from_config` (L3204): load is the
    /// caller's job, then the provider is switched (which reloads the engine's
    /// stored values), the Anthropic gateway memory is seeded, and the base
    /// mode is applied — in that order, exactly where Python did it.
    pub fn open(cfg: Config, has_job: bool, headings: String, labels: String) -> Self {
        let mut dialog = Self {
            tab: SettingsTab::General,
            cfg,
            show_key: false,
            status: None,
            confirm_reset: false,
            groups: [false; 3],
            headings: EditorContent::with_text(&headings),
            labels: EditorContent::with_text(&labels),
            has_job,
            anthropic_custom_url: String::new(),
            data_dir: config::config_dir(),
        };
        // `switch_provider` reads the incoming provider out of the config it is
        // handed, so the field is bound before the borrow.
        let provider = dialog.cfg.provider;
        config::switch_provider(&mut dialog.cfg, provider);
        if dialog.cfg.provider == Provider::Anthropic {
            dialog.seed_anthropic_memory();
            let mode = dialog.cfg.anthropic_base_mode.clone();
            dialog.apply_anthropic_base_mode(&mode);
        }
        dialog
    }

    /// Remember a custom Anthropic gateway that is currently in the field, so
    /// switching to "default" and back does not lose it (L3440).
    fn seed_anthropic_memory(&mut self) {
        let base = self.cfg.base_url.trim();
        if !base.is_empty() && base.trim_end_matches('/') != ANTHROPIC_API_BASE_URL {
            self.anthropic_custom_url = base.to_string();
        }
    }

    /// `_apply_anthropic_base_mode` (L3817): point the field at the direct
    /// endpoint or the remembered gateway. The field's enabled state is the
    /// view's job (`on_input_maybe`), driven off the mode.
    pub fn apply_anthropic_base_mode(&mut self, mode: &str) {
        self.cfg.anthropic_base_mode = mode.to_string();
        let current = self.cfg.base_url.trim().to_string();
        let is_custom_gateway =
            !current.is_empty() && current.trim_end_matches('/') != ANTHROPIC_API_BASE_URL;
        if mode == "custom" {
            // The remembered gateway wins; otherwise a custom gateway already
            // in the field is adopted (and remembered).
            if self.anthropic_custom_url.is_empty() && is_custom_gateway {
                self.anthropic_custom_url = current;
            }
            self.cfg.base_url = self.anthropic_custom_url.clone();
        } else {
            // "default": a custom gateway in the field is remembered for the
            // next switch to "custom", and the field resets to the direct URL.
            if is_custom_gateway {
                self.anthropic_custom_url = current;
            }
            self.cfg.base_url = ANTHROPIC_API_BASE_URL.to_string();
        }
    }

    /// `_on_provider_changed` (L3405): stash the typed values into the
    /// outgoing engine's profile, reload the incoming engine's, and re-seed the
    /// Anthropic memory when landing on Anthropic. A no-op switch leaves the
    /// state already consistent, so it returns early.
    pub fn set_provider(&mut self, new: Provider) {
        if new == self.cfg.provider {
            return;
        }
        self.cfg.api_key = self.cfg.api_key.trim().to_string();
        self.cfg.base_url = self.cfg.base_url.trim().to_string();
        self.cfg.model = self.cfg.model.trim().to_string();
        self.cfg.gemini_proxy = self.cfg.gemini_proxy.trim().to_string();
        self.cfg.key_url = self.cfg.key_url.trim().to_string();
        if self.cfg.provider == Provider::Anthropic && self.cfg.anthropic_base_mode == "custom" {
            self.anthropic_custom_url = self.cfg.base_url.clone();
        }
        if self.cfg.provider == Provider::Gemini {
            self.cfg.gemini_endpoint_version = 1;
        }
        config::switch_provider(&mut self.cfg, new);
        if new == Provider::Anthropic {
            self.seed_anthropic_memory();
            let mode = self.cfg.anthropic_base_mode.clone();
            self.apply_anthropic_base_mode(&mode);
        }
    }

    /// `_collect` (L3842): trim the editable fields, resolve the Anthropic
    /// base URL from the mode, stamp the Gemini endpoint version, and sync the
    /// active profile. The theme / language / quality / structure fields are
    /// already on [`Config`] (the widgets write them directly), so they are not
    /// re-read here.
    pub fn collect(&self) -> Config {
        let mut cfg = self.cfg.clone();
        cfg.api_key = cfg.api_key.trim().to_string();
        cfg.model = cfg.model.trim().to_string();
        cfg.gemini_proxy = cfg.gemini_proxy.trim().to_string();
        cfg.key_url = cfg.key_url.trim().to_string();
        if cfg.provider == Provider::Anthropic {
            cfg.base_url = if cfg.anthropic_base_mode == "custom" {
                cfg.base_url.trim().to_string()
            } else {
                ANTHROPIC_API_BASE_URL.to_string()
            };
        } else {
            cfg.base_url = cfg.base_url.trim().to_string();
        }
        if cfg.provider == Provider::Gemini {
            cfg.gemini_endpoint_version = 1;
        }
        config::sync_active_profile(&mut cfg);
        cfg
    }

    /// `refresh_from_config` (L3250): seed the template editors from the
    /// book's stored structure — `"\n".join(structure.get("headings", []))`
    /// and the labels equivalent.
    pub fn template_seed(structure: Option<&Value>) -> (String, String) {
        fn join_list(structure: Option<&Value>, key: &str) -> String {
            structure
                .and_then(|value| value.get(key))
                .and_then(Value::as_array)
                .map(|array| {
                    array
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default()
        }
        (
            join_list(structure, "headings"),
            join_list(structure, "labels"),
        )
    }

    /// `save` (L3980): `[x.strip() for x in plain.splitlines() if x.strip()]`
    /// — the trimmed, non-empty lines of an editor, in order.
    pub fn structure_lines(content: &EditorContent) -> Vec<String> {
        content
            .text()
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(String::from)
            .collect()
    }
}

// --------------------------------------------------------------------------
// The panel
// --------------------------------------------------------------------------

/// The settings panel, drawn over the workspace by [`crate::dialogs::overlay`].
///
/// The layout follows `SettingsDialog.__init__`: the title, the tab bar, the
/// scrollable tab body, the dialog's own status line, the reset confirmation
/// when it is up, and the buttons — reset on one end, cancel and the accented
/// save on the other, mirrored for RTL like every other row.
pub fn panel(app: &App) -> Element<'_, Message> {
    let Some(dialog) = app.settings.as_ref() else {
        return column![].into();
    };

    let mut rows: Vec<Element<'_, Message>> = vec![
        text(s("settings_title"))
            .font(crate::view::title_font())
            .into(),
        tab_bar(app, dialog),
        // The tab body's height, and the one number the whole dialog hangs off.
        //
        // The panel is capped at 680 logical pixels (the window is 880 tall, and
        // a dialog that fills it reads as a second window rather than a sheet
        // over one). The title, tab bar, status line and button row take about
        // 200 of that, so the scroll area gets the remainder — a larger number
        // pushes the buttons off the bottom of the cap, which is what a fixed
        // `QScrollArea` inside a fixed-height dialog does not let happen.
        scrollable(container(pane(app, dialog)).style(panel_background))
            .width(Length::Fill)
            .height(440.0)
            .style(transparent_scrollable)
            .into(),
    ];

    if let Some(status) = dialog.status.as_deref() {
        rows.push(
            text(status.to_string())
                .size(12)
                .width(Length::Fill)
                .color(hint_color(&app.iced_theme()))
                .into(),
        );
    }

    if dialog.confirm_reset {
        rows.push(reset_confirm(app));
    }

    rows.push(button_row(app));

    let body = column(rows).spacing(10).padding(Padding {
        top: 16.0,
        right: 16.0,
        bottom: 16.0,
        left: 16.0,
    });

    // The panel sizes itself to its content, capped at the window's height.
    // `height(Length::Fill)` with a `max_height` left the panel painting only
    // part of its own box — the rest showed the scrim through — because the
    // centring container hands a `Fill` child the whole window and the cap then
    // clips without repainting.
    container(body)
        .width(640.0)
        .max_height(680.0)
        .style(crate::dialogs::dialog_panel)
        .into()
}

/// The tab body's background — the panel's own colour.
///
/// A `Column` paints nothing at all, so whatever the scrollable's viewport
/// draws underneath shows through its gaps. That is the panel's background here
/// rather than the scrim, which is what makes the dialog read as one surface.
fn panel_background(theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::from(theme.palette().background)),
        ..container::Style::default()
    }
}

/// The tab body's scrollable, without its own background.
///
/// A `Scrollable` paints a `container::Style` of its own, and the default one is
/// opaque — which put a band of its colour over the pane. Clearing it lets
/// [`panel_background`] show through, which is what Qt's `QScrollArea` does over
/// its frame (`setStyleSheet("background: transparent;")`).
fn transparent_scrollable(theme: &Theme, status: scrollable::Status) -> scrollable::Style {
    let mut style = scrollable::default(theme, status);
    style.container.background = None;
    style
}

/// The current tab's body.
fn pane<'a>(app: &App, dialog: &'a SettingsDialog) -> Element<'a, Message> {
    match dialog.tab {
        SettingsTab::General => general_pane(app, dialog),
        SettingsTab::Keys => keys_pane(app, dialog),
        SettingsTab::Advanced => advanced_pane(app, dialog),
    }
}

/// The three tab buttons — `QTabWidget`'s tabs. The active one is accented,
/// the way the selected tab read.
fn tab_bar<'a>(app: &App, dialog: &'a SettingsDialog) -> Element<'a, Message> {
    let tabs = [
        (SettingsTab::General, s("settings_tab_general")),
        (SettingsTab::Keys, s("settings_tab_keys")),
        (SettingsTab::Advanced, s("settings_tab_advanced")),
    ];
    let mut buttons: Vec<Element<'_, Message>> = Vec::new();
    for (tab, label) in tabs {
        let mut button = button(text(label)).on_press(Message::SettingsTab(tab));
        if dialog.tab == tab {
            button = button.style(crate::dialogs::primary_button);
        }
        buttons.push(button.into());
    }
    row_mirrored(app, 8, buttons).into()
}

/// The dialog's buttons — the connection test on one end (`btn_test`, L3177;
/// while a test runs the button *is* Cancel, L3930), reset next to it, and
/// cancel and the accented save on the other.
fn button_row(app: &App) -> Element<'_, Message> {
    let testing = app
        .test
        .as_ref()
        .is_some_and(|state| !state.done.load(Ordering::Relaxed));
    let test_label = if testing {
        s("test_cancel_btn")
    } else {
        s("test_btn")
    };
    let children = vec![
        button(text(test_label))
            .on_press(Message::SettingsTest)
            .into(),
        button(text(s("reset_settings_btn")))
            .on_press(Message::SettingsReset)
            .into(),
        space::horizontal().into(),
        button(text(s("cancel_plain")))
            .on_press(Message::SettingsCancel)
            .into(),
        button(text(s("save_btn")))
            .on_press(Message::SettingsSave)
            .style(crate::dialogs::primary_button)
            .into(),
    ];
    row_mirrored(app, 10, children).into()
}

/// The reset confirmation — `QMessageBox.question` (L3893) drawn inside the
/// dialog. "Yes" resets and re-opens the form; "No" keeps it.
fn reset_confirm(app: &App) -> Element<'_, Message> {
    let body = column(vec![
        text(s("reset_settings_title"))
            .font(crate::view::title_font())
            .into(),
        text(s("reset_settings_confirm"))
            .size(12)
            .width(Length::Fill)
            .into(),
        row_mirrored(
            app,
            10,
            vec![
                button(text(s("reset_no")))
                    .on_press(Message::SettingsResetNo)
                    .into(),
                button(text(s("reset_yes")))
                    .on_press(Message::SettingsResetYes)
                    .style(crate::dialogs::primary_button)
                    .into(),
            ],
        )
        .into(),
    ])
    .spacing(8);

    container(body)
        .padding(Padding {
            top: 12.0,
            right: 14.0,
            bottom: 12.0,
            left: 14.0,
        })
        .width(Length::Fill)
        .style(crate::dialogs::dialog_panel)
        .into()
}

// --------------------------------------------------------------------------
// Tabs
// --------------------------------------------------------------------------

/// `_lay_general` (L2662): engine, quality and structure, spaced 12.
fn general_pane<'a>(app: &App, dialog: &'a SettingsDialog) -> Element<'a, Message> {
    let engine = column![
        crate::dialogs::section(s("engine_section")),
        row![
            text(s("engine_label")),
            pick_list(
                ProviderChoice::ALL,
                Some(ProviderChoice(dialog.cfg.provider)),
                |choice| Message::SettingsProvider(choice.provider()),
            )
            .width(Length::Fill),
        ]
        .spacing(8),
        row![
            text(s("model_label")),
            text_input(
                model_placeholder(dialog.cfg.provider).as_str(),
                dialog.cfg.model.as_str(),
            )
            .on_input(Message::SettingsModel)
            .width(Length::Fill),
        ]
        .spacing(8),
    ]
    .spacing(8);

    let quality = column![
        crate::dialogs::section(s("quality_section")),
        row![
            text(s("quality_label")),
            pick_list(
                QualityChoice::ALL,
                Some(QualityChoice(dialog.cfg.quality_mode())),
                |choice| Message::SettingsQuality(choice.quality()),
            )
            .width(Length::Fill),
        ]
        .spacing(8),
        hint(app, s("quality_hint")),
        checkbox(dialog.cfg.gemini_fallback)
            .label(s("gemini_fallback_chk"))
            .on_toggle(Message::SettingsGeminiFallback),
    ]
    .spacing(8);

    let mut structure = column![
        crate::dialogs::section(s("structure_section")),
        checkbox(dialog.cfg.structure_auto)
            .label(s("struct_auto"))
            .on_toggle(Message::SettingsStructureAuto),
        checkbox(dialog.cfg.structure_ai)
            .label(s("struct_ai"))
            .on_toggle(Message::SettingsStructureAi),
        checkbox(dialog.cfg.structure_editor)
            .label(s("struct_editor"))
            .on_toggle(Message::SettingsStructureEditor),
    ]
    .spacing(8);
    // The editor block is visible only while "show the template editor" is
    // ticked (L3102-3103), and lands inside the structure section.
    if dialog.cfg.structure_editor {
        structure = structure.push(editor_block(app, dialog));
    }

    column(vec![engine.into(), quality.into(), structure.into()])
        .spacing(12)
        .padding(Padding {
            top: 4.0,
            right: 4.0,
            bottom: 4.0,
            left: 4.0,
        })
        .width(Length::Fill)
        .into()
}

/// `_lay_keys` (L2665): the key section first, then the service section, then
/// the encryption note at the tab level.
fn keys_pane<'a>(app: &App, dialog: &'a SettingsDialog) -> Element<'a, Message> {
    // --- the key section ---
    let mut key_children: Vec<Element<'_, Message>> = vec![
        crate::dialogs::section(s("key_section")),
        row![
            text(s("api_label")),
            text_input(
                key_placeholder(dialog.cfg.provider).as_str(),
                dialog.cfg.api_key.as_str(),
            )
            .secure(!dialog.show_key)
            .on_input(Message::SettingsApiKey)
            .width(Length::Fill),
            checkbox(dialog.show_key)
                .label(s("show_key"))
                .on_toggle(Message::SettingsShowKey),
        ]
        .spacing(8)
        .into(),
    ];

    // The get-key row: the button is provider-specific, and OpenAI's only
    // appears once a key-page URL has been typed (`_update_get_key_visibility`,
    // L3476). The hint is always visible.
    let get_key_label = match dialog.cfg.provider {
        Provider::Gemini => s("get_key_gemini"),
        Provider::Anthropic => s("get_key_anthropic"),
        Provider::OpenAi => s("get_key_custom"),
    };
    let mut get_key_row: Vec<Element<'_, Message>> = Vec::new();
    if dialog.cfg.provider != Provider::OpenAi || !dialog.cfg.key_url.trim().is_empty() {
        get_key_row.push(
            button(text(get_key_label))
                .on_press(Message::SettingsGetKey)
                .into(),
        );
    }
    get_key_row.push(hint(app, s("get_key_hint")));
    key_children.push(row_mirrored(app, 8, get_key_row).into());

    let key_section = column(key_children).spacing(8);

    // --- the service section ---
    let mut service_children: Vec<Element<'_, Message>> =
        vec![crate::dialogs::section(s("service_section"))];
    match dialog.cfg.provider {
        Provider::OpenAi => {
            service_children.push(
                row![
                    text(s("base_label")),
                    text_input(
                        config::OPENAI_LOOPBACK_BASE_URL,
                        dialog.cfg.base_url.as_str(),
                    )
                    .on_input(Message::SettingsBaseUrl)
                    .width(Length::Fill),
                ]
                .spacing(8)
                .into(),
            );
            service_children.push(
                row![
                    text(s("key_page_url_label")),
                    text_input(s("key_page_url_ph").as_str(), dialog.cfg.key_url.as_str(),)
                        .on_input(Message::SettingsKeyUrl)
                        .width(Length::Fill),
                ]
                .spacing(8)
                .into(),
            );
            service_children.push(hint(app, s("key_page_url_hint")));
            service_children.push(hint(app, s("local_hint")));
        }
        Provider::Anthropic => {
            let is_custom = dialog.cfg.anthropic_base_mode == "custom";
            service_children.push(
                row![
                    text(s("anthropic_base_mode_label")),
                    pick_list(
                        AnthropicBaseChoice::all(),
                        Some(AnthropicBaseChoice(dialog.cfg.anthropic_base_mode.clone())),
                        |choice| Message::SettingsAnthropicBaseMode(choice.0),
                    ),
                    text_input(
                        s("anthropic_base_ph").as_str(),
                        dialog.cfg.base_url.as_str(),
                    )
                    .on_input_maybe(is_custom.then_some(Message::SettingsBaseUrl))
                    .width(Length::Fill),
                ]
                .spacing(8)
                .into(),
            );
            service_children.push(hint(app, s("anthropic_hint")));
        }
        Provider::Gemini => {
            service_children.push(
                row![
                    text(s("gemini_endpoint_label")),
                    text_input(
                        s("gemini_endpoint_ph").as_str(),
                        dialog.cfg.base_url.as_str(),
                    )
                    .on_input(Message::SettingsBaseUrl)
                    .width(Length::Fill),
                ]
                .spacing(8)
                .into(),
            );
            service_children.push(hint(app, s("gemini_endpoint_hint")));
        }
    }
    let service_section = column(service_children).spacing(8);

    column(vec![
        key_section.into(),
        service_section.into(),
        hint(app, s("encrypt_note")),
    ])
    .spacing(12)
    .padding(Padding {
        top: 4.0,
        right: 4.0,
        bottom: 4.0,
        left: 4.0,
    })
    .width(Length::Fill)
    .into()
}

/// `_lay_adv` (L2666): the hint, then the three collapsible groups.
fn advanced_pane<'a>(app: &App, dialog: &'a SettingsDialog) -> Element<'a, Message> {
    let appearance = column![
        row![
            text(s("theme_label")),
            pick_list(
                ThemeChoice::ALL,
                Some(ThemeChoice(dialog.cfg.theme)),
                |choice| Message::SettingsTheme(choice.theme()),
            )
            .width(Length::Fill),
        ]
        .spacing(8),
        row![
            text(s("ui_lang_label")),
            pick_list(
                UiLangChoice::ALL,
                Some(UiLangChoice(dialog.cfg.ui_lang)),
                |choice| Message::SettingsUiLang(choice.lang()),
            )
            .width(Length::Fill),
        ]
        .spacing(8),
        hint(app, s("ui_lang_hint")),
    ]
    .spacing(8);

    // The advanced-connection group is Gemini-only content; every other engine
    // gets an empty body (the group still shows, with its header).
    let advanced_connection = if dialog.cfg.provider == Provider::Gemini {
        column![
            row![
                text(s("gemini_proxy_label")),
                text_input(
                    s("gemini_proxy_ph").as_str(),
                    dialog.cfg.gemini_proxy.as_str(),
                )
                .on_input(Message::SettingsGeminiProxy)
                .width(Length::Fill),
            ]
            .spacing(8),
            hint(app, s("gemini_proxy_hint")),
        ]
        .spacing(8)
    } else {
        column![]
    };

    let data = column![row![
        text(dialog.data_dir.to_string_lossy().to_string())
            .size(12)
            .color(dir_color(&app.iced_theme()))
            .width(Length::Fill),
        tooltip(
            button(text(s("open_folder"))).on_press(Message::SettingsOpenFolder),
            text(s("open_folder_tip")),
            TooltipPosition::Top,
        ),
    ]
    .spacing(8),]
    .spacing(8);

    column(vec![
        hint(app, s("adv_hint")),
        adv_group(
            app,
            0,
            s("appearance_section"),
            dialog.groups[0],
            appearance.into(),
        ),
        adv_group(
            app,
            1,
            s("adv_connection_section"),
            dialog.groups[1],
            advanced_connection.into(),
        ),
        adv_group(app, 2, s("data_section"), dialog.groups[2], data.into()),
    ])
    .spacing(10)
    .padding(Padding {
        top: 8.0,
        right: 8.0,
        bottom: 8.0,
        left: 8.0,
    })
    .width(Length::Fill)
    .into()
}

/// The template editors — `headings_label`/`labels_label` (L3070-3104), inside
/// the structure section. Enabled only when a book is open; the hint names the
/// job or the no-job case.
fn editor_block<'a>(app: &App, dialog: &'a SettingsDialog) -> Element<'a, Message> {
    // A `TextEditor`'s own `width` takes `Pixels`, not `Length`, so the fill is
    // done by the wrapping container below instead.
    let headings = TextEditor::new(&dialog.headings)
        .placeholder(s("headings_ph"))
        .height(84.0);
    let labels = TextEditor::new(&dialog.labels)
        .placeholder(s("labels_ph"))
        .height(64.0);

    // No `on_action` leaves a 0.14 `TextEditor` inert — that is the
    // `setEnabled(False)` lock, read from `has_job`.
    let headings = if dialog.has_job {
        headings.on_action(Message::SettingsHeadingsAction)
    } else {
        headings
    };
    let labels = if dialog.has_job {
        labels.on_action(Message::SettingsLabelsAction)
    } else {
        labels
    };

    let hint_key = if dialog.has_job {
        "editor_hint_job"
    } else {
        "editor_hint_nojob"
    };

    column(vec![
        text(s("headings_label")).into(),
        headings.into(),
        text(s("labels_label")).into(),
        labels.into(),
        hint(app, s(hint_key)),
    ])
    .spacing(6)
    // `setContentsMargins(4, 8, 4, 0)` is Qt's left/top/right/bottom order.
    .padding(Padding {
        top: 8.0,
        right: 4.0,
        bottom: 0.0,
        left: 4.0,
    })
    .width(Length::Fill)
    .into()
}

/// One collapsible advanced group — `_AdvGroupHeader` (L2522). The whole header
/// row is the toggle; the body is indented on the reading side and only drawn
/// while open.
fn adv_group<'a>(
    app: &App,
    index: usize,
    title: String,
    open: bool,
    body: Element<'a, Message>,
) -> Element<'a, Message> {
    let theme = app.iced_theme();
    // Vazirmatn carries no arrow glyphs, so ‹ › stand in for Qt's
    // down/left/right arrows; the direction mirrors with the layout.
    let arrow = if open != app.rtl() { "‹" } else { "›" };
    let header = button(
        row![
            text(arrow).color(arrow_color(&theme)),
            text(title).font(crate::view::title_font()),
        ]
        .spacing(8),
    )
    .on_press(Message::SettingsGroup(index))
    .width(Length::Fill)
    .style(button::text)
    .padding(Padding {
        top: 10.0,
        right: 12.0,
        bottom: 10.0,
        left: 12.0,
    });

    let mut frame_children: Vec<Element<'a, Message>> = vec![header.into()];
    if open {
        let indent = if app.rtl() {
            Padding {
                top: 2.0,
                right: 40.0,
                bottom: 14.0,
                left: 14.0,
            }
        } else {
            Padding {
                top: 2.0,
                right: 14.0,
                bottom: 14.0,
                left: 40.0,
            }
        };
        frame_children.push(container(body).padding(indent).width(Length::Fill).into());
    }

    container(column(frame_children).spacing(0))
        .width(Length::Fill)
        .style(group_style)
        .into()
}

// --------------------------------------------------------------------------
// Helpers
// --------------------------------------------------------------------------

/// A row, mirrored for RTL — the same hand-rolled reversal [`crate::view::hbar`]
/// uses, because iced has no layout direction.
fn row_mirrored<'a>(
    app: &App,
    spacing: u32,
    children: Vec<Element<'a, Message>>,
) -> Row<'a, Message> {
    row(crate::view::mirror_row(app, children)).spacing(spacing)
}

/// A muted hint line — size 12, full width, word-wrapped. The settings hint
/// colour is `#64748b` on light (not [`crate::view::hint_color`]'s `#57534a`),
/// locked by the regression tests.
fn hint(app: &App, content: String) -> Element<'static, Message> {
    text(content)
        .size(12)
        .color(hint_color(&app.iced_theme()))
        .width(Length::Fill)
        .into()
}

fn hint_color(theme: &Theme) -> Color {
    // `#a39e93` on dark, `#64748b` on light (L2698/L2747/L2955).
    match theme {
        Theme::Dark => Color::from_rgb(0.639, 0.620, 0.576),
        _ => Color::from_rgb(0.392, 0.455, 0.545),
    }
}

/// `lbl_data_dir`'s muted colour — `#b3aea0` on dark, `#57534a` on light
/// (L2980).
fn dir_color(theme: &Theme) -> Color {
    match theme {
        Theme::Dark => Color::from_rgb(0.702, 0.682, 0.627),
        _ => Color::from_rgb(0.341, 0.325, 0.290),
    }
}

/// The group arrow's colour — `#a09c8f` on dark, `#7d7462` on light (L260/L308).
fn arrow_color(theme: &Theme) -> Color {
    match theme {
        Theme::Dark => Color::from_rgb(0.627, 0.612, 0.561),
        _ => Color::from_rgb(0.490, 0.455, 0.384),
    }
}

/// `QFrame#advGroup` (L255/L303): a rounded, bordered card in the group's own
/// background.
fn group_style(theme: &Theme) -> container::Style {
    let (background, border) = match theme {
        Theme::Dark => (
            Color::from_rgb(0.110, 0.106, 0.086),
            Color::from_rgb(0.216, 0.212, 0.173),
        ),
        _ => (
            Color::from_rgb(0.992, 0.988, 0.973),
            Color::from_rgb(0.702, 0.659, 0.533),
        ),
    };
    container::Style {
        background: Some(Background::from(background)),
        border: Border {
            color: border,
            width: 1.0,
            radius: 8.0.into(),
        },
        ..container::Style::default()
    }
}

/// The model field's placeholder, per engine (L3465-3473).
fn model_placeholder(provider: Provider) -> String {
    match provider {
        Provider::OpenAi => s("model_ph_openai"),
        Provider::Anthropic => s("model_ph_anthropic"),
        Provider::Gemini => s("model_ph_gemini"),
    }
}

/// The key field's placeholder, per engine (L3465-3473).
fn key_placeholder(provider: Provider) -> String {
    match provider {
        Provider::OpenAi => s("key_ph_local"),
        Provider::Anthropic => s("key_ph_anthropic"),
        Provider::Gemini => s("key_ph_gemini"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `template_seed` joins a structure's `headings`/`labels` arrays into the
    /// newline-separated text the editors show, and is empty without one.
    #[test]
    fn template_seed_joins_the_stored_lists() {
        let structure = serde_json::json!({
            "headings": ["فصل اول", "Chapter 2"],
            "labels": ["بیشتر بدانید"],
        });
        let (headings, labels) = SettingsDialog::template_seed(Some(&structure));
        assert_eq!(headings, "فصل اول\nChapter 2");
        assert_eq!(labels, "بیشتر بدانید");

        // No structure: both editors start empty.
        let (headings, labels) = SettingsDialog::template_seed(None);
        assert_eq!(headings, "");
        assert_eq!(labels, "");
    }

    /// `structure_lines` is `[x.strip() for x in plain.splitlines() if
    /// x.strip()]` — trimmed, non-empty, in order.
    #[test]
    fn structure_lines_trims_and_drops_empties() {
        let content = EditorContent::with_text("  a  \n\n b \n\nc\n");
        assert_eq!(
            SettingsDialog::structure_lines(&content),
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );

        let empty = EditorContent::with_text("  \n \n");
        assert!(SettingsDialog::structure_lines(&empty).is_empty());
    }
}
