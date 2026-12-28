//! The modal dialogs — `BatchDialog` (L4016) here, the settings dialog in
//! slice 5.
//!
//! iced has no modal widget: a dialog is a panel drawn *over* the workspace in
//! a [`Stack`], with [`opaque`] swallowing the clicks so the window behind
//! cannot be used while it is up. That is the same contract as Qt's
//! `QDialog::exec()` — the app keeps running, but only the dialog takes input.
//!
//! ## Two independent radio groups
//!
//! 3.4.16 (L4044): the range and the keep/restart choice are **two** groups,
//! not four options in one list. Qt's `QButtonGroup` made that explicit; here
//! it is two enums ([`RangeChoice`], [`ResumeChoice`]), which is why clicking
//! "a specific range" no longer silently clears "restart".
//!
//! ## Spin boxes become text inputs
//!
//! `QSpinBox` clamps as you type and has up/down arrows; 0.14's `text_input`
//! has neither, so the fields hold strings and are clamped on read
//! ([`BatchDialog::page_field`]). The estimate line still updates on every
//! keystroke, which is what `_update_estimate` did.

use crate::batch::{BatchParams, DEFAULT_DELAY_SEC, MAX_DELAY_SEC};
use crate::strings::{num, s, s_fmt};
use crate::{App, Message};

use iced::widget::{
    button, checkbox, column, container, radio, row, scrollable, text, text_input, Column,
};
use iced::{Element, Length};

/// Which end of the range the user picked — `radio_all` / `radio_range`
/// (L4059/L4064).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RangeChoice {
    /// The whole book, translated page by page, skipping what is stored.
    #[default]
    All,
    /// `[from_page, to_page]`, 1-based and inclusive.
    Specific,
}

/// Keep the saved translations, or start over — `radio_keep` / `radio_restart`
/// (L4106/L4110). Only offered when the job already has translations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResumeChoice {
    /// Continue from the first unfinished page.
    #[default]
    Keep,
    /// Delete the saved translations and translate the range again.
    Restart,
}

/// One `QMessageBox` notice (`on_batch_quota` L6022, `on_batch_finished`
/// L6027, `on_batch_failed` L6032) — a title and a body behind a single OK
/// button. `Message` must be `Debug + Clone`, so this derives both.
#[derive(Debug, Clone)]
pub struct MessageBox {
    pub title: String,
    pub body: String,
}

/// `BatchDialog.__init__'s state (L4019) — the form, before it is accepted.
///
/// The three numeric fields are strings because 0.14 has no spin box; they are
/// clamped by [`BatchDialog::page_field`] / [`BatchDialog::delay_field`] rather
/// than as-you-type, which is the one behavioural difference from `QSpinBox`.
#[derive(Debug, Clone)]
pub struct BatchDialog {
    /// `self._total` — the book's page count.
    pub total: usize,
    /// `job.count()` at open: whether the resume choice is offered at all
    /// (L4103), and what `resume_text` says.
    pub completed: usize,
    pub range: RangeChoice,
    pub from_page: String,
    pub to_page: String,
    pub resume: ResumeChoice,
    /// `chk_structure`, defaulting to `structure_auto`.
    pub structure: bool,
    /// `chk_qc`, default checked (L4128).
    pub qc: bool,
    pub delay: String,
}

impl BatchDialog {
    /// `BatchDialog(total_pages, job, structure_default=…)` (L4019): the
    /// defaults are Python's — the whole book, "keep", structure from the
    /// config, QC on, and the delay from `CONFIG_DEFAULTS`.
    pub fn open(total: usize, completed: usize, structure_default: bool) -> Self {
        Self {
            total,
            completed,
            range: RangeChoice::All,
            // `spin_start` starts at 1 and `spin_end` at the last page.
            from_page: "1".to_string(),
            to_page: total.max(1).to_string(),
            resume: ResumeChoice::Keep,
            structure: structure_default,
            qc: true,
            delay: DEFAULT_DELAY_SEC.to_string(),
        }
    }

    /// `range_0based()` (L4219): the chosen range, 0-based and inclusive, with
    /// a reversed pair sorted. The whole-book branch ignores the fields.
    pub fn range_0based(&self) -> (i64, i64) {
        if self.range == RangeChoice::Specific {
            let a = self.page_field(&self.from_page, 1);
            let b = self.page_field(&self.to_page, self.total.max(1) as i64);
            // Python converted to 0-based *before* sorting (L4220), so a
            // reversed pair sorts as indices rather than as page numbers —
            // the same pair either way, but the order of the two steps is the
            // difference between (2, 5) and (3, 6).
            let (a, b) = if a > b { (b, a) } else { (a, b) };
            return (a - 1, b - 1);
        }
        (0, self.total.saturating_sub(1) as i64)
    }

    /// `wants_restart()` (L4202).
    pub fn wants_restart(&self) -> bool {
        self.completed > 0 && self.resume == ResumeChoice::Restart
    }

    /// A 1-based page field, clamped to `1..=max(1, total)` — `QSpinBox`'s
    /// range. An unparseable field falls back to `fallback`, which is what
    /// keeps the estimate line honest while the user is typing.
    fn page_field(&self, value: &str, fallback: i64) -> i64 {
        let parsed = value.trim().parse::<i64>().ok();
        let mut value = parsed.unwrap_or(fallback);
        value = value.clamp(1, (self.total.max(1)) as i64);
        if value != fallback && parsed.is_none() {
            value = fallback;
        }
        value
    }

    /// The delay field, clamped to `0..=30` — `spin_delay.setRange(0, 30)`
    /// (L4135).
    fn delay_field(&self) -> u64 {
        self.delay
            .trim()
            .parse::<u64>()
            .unwrap_or(DEFAULT_DELAY_SEC)
            .min(MAX_DELAY_SEC)
    }

    /// `_update_estimate` (L4206): `(pages in this run, still untranslated)`.
    ///
    /// With "restart" every page in the range is translated again; otherwise
    /// only the ones the job is missing.
    pub fn estimate(&self, missing: usize) -> (usize, usize) {
        let (start, end) = self.range_0based();
        let count = (end - start + 1).max(0) as usize;
        let remaining = if self.wants_restart() {
            count
        } else {
            missing.min(count)
        };
        (count, remaining)
    }

    /// The accepted outcome. `structure_block` is filled in by the caller —
    /// `start_batch` (L5885) analyses the book's structure first, and the
    /// dialog only says whether the block should be used at all.
    pub fn params(&self, structure_block: Option<String>) -> BatchParams {
        let (start, end) = self.range_0based();
        BatchParams {
            start,
            end,
            structure_block,
            qc: self.qc,
            delay_sec: self.delay_field(),
            restart: self.wants_restart(),
        }
    }
}

/// The overlay: whichever dialog is up, drawn over the workspace.
///
/// iced has no modal, so a dialog is a `Stack` — the workspace behind it, then
/// [`opaque`] around a centred panel, which swallows the clicks. Four things
/// can be up, in precedence order: a [`MessageBox`] notice (the batch run's
/// `QMessageBox`es — top-most, because it is the most recent report), the
/// settings dialog (the validation paths redirect to it), the Anthropic cost
/// question ([`BatchState::cost`]) and the batch dialog ([`BatchState::dialog`]).
pub fn overlay(app: &App) -> Element<'_, Message> {
    let panel = if let Some(msg) = app.message.as_ref() {
        message_panel(msg)
    } else if app.settings.is_some() {
        crate::settings::panel(app)
    } else if let Some(cost) = app.batch.cost.as_deref() {
        cost_panel(cost)
    } else if app.batch.dialog.is_some() {
        batch_panel(app)
    } else {
        return column![].into();
    };

    iced::widget::opaque(
        container(panel)
            .width(Length::Fill)
            .height(Length::Fill)
            .center_x(Length::Fill)
            .center_y(Length::Fill)
            .style(backdrop),
    )
}

/// The sheet under the modal: a Qt `QDialog::exec` is a separate window over a
/// bright parent, so nothing dims; an overlay inside a `Stack` has to darken
/// what is under it, or the panel reads as part of the window behind it.
fn backdrop(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(iced::Background::from(iced::Color::from_rgba(
            0.0, 0.0, 0.0, 0.5,
        ))),
        ..container::Style::default()
    }
}

/// `QMessageBox`'s stand-in — the cost estimate `start_batch` (L5853) asks
/// before an expensive run, in place of Python's `QMessageBox.question`.
///
/// The body is pre-rendered by the shell (`App::cost_body`), because it is a
/// localized paragraph with six placeholders and the token counts lose
/// Python's `:,` grouping (§9.3).
fn cost_panel<'a>(body: &'a str) -> Element<'a, Message> {
    let panel = column![
        text(s("anthropic_cost_title")).font(crate::view::title_font()),
        text(body.to_string()).size(13).width(Length::Fill),
        row![
            button(text(s("cancel_plain"))).on_press(Message::BatchCostCancel),
            button(text(s("start_btn")))
                .on_press(Message::BatchCostGo)
                .style(primary_button),
        ]
        .spacing(10),
    ]
    .spacing(12);

    modal_panel(panel)
}

/// `QMessageBox`'s other stand-in — the batch run's notices
/// (`on_batch_quota`/`on_batch_finished`/`on_batch_failed`), which Python
/// showed as modals with a single OK button. The OK string is not in the
/// table (Qt supplied a standard button), so `scripts/gen_ui_strings.py`
/// adds it; until then `s("ok_btn")` falls back to the key.
fn message_panel(msg: &MessageBox) -> Element<'_, Message> {
    let panel = column![
        text(msg.title.clone()).font(crate::view::title_font()),
        text(msg.body.clone()).size(13).width(Length::Fill),
        row![button(text(s("ok_btn")))
            .on_press(Message::MessageBoxOk)
            .style(primary_button),]
        .spacing(10),
    ]
    .spacing(12);

    modal_panel(panel)
}

/// The dialog's title bar and body — the whole overlay panel.
///
/// Layout follows `BatchDialog.__init__`: the range section, the resume
/// section (only when there is something to resume), the options, the estimate
/// line and the two buttons, in that order, with `btn_start` the accented one
/// (تفویق بصری: "start bold, cancel neutral", L4149).
fn batch_panel(app: &App) -> Element<'_, Message> {
    let Some(dialog) = app.batch.dialog.clone() else {
        return column![].into();
    };

    let (start, end) = dialog.range_0based();
    let missing = app
        .book
        .as_ref()
        .map(|book| book.job.missing_pages(start, end).len())
        .unwrap_or(0);
    let (count, remaining) = dialog.estimate(missing);

    // --- section 1: the range ---
    let range_group = row![
        radio(
            s_fmt(
                "all_pages",
                &[
                    ("n", &num(dialog.total)),
                    ("m", &num(missing_of(app, dialog.total))),
                ]
            ),
            RangeChoice::All,
            Some(dialog.range),
            Message::BatchRange,
        ),
        radio(
            s("range_radio"),
            RangeChoice::Specific,
            Some(dialog.range),
            Message::BatchRange,
        ),
    ]
    .spacing(10);

    // `_update_range_enabled` (L4196): the two fields are only live for a
    // specific range. iced's `text_input` is disabled without a callback, so
    // the lock is `on_input_maybe(None)` plus muted colours.
    let range_live = dialog.range == RangeChoice::Specific;
    let from_field = text_input(s("from_page").as_str(), dialog.from_page.as_str())
        .on_input_maybe(range_live.then_some(Message::BatchFromPage))
        .width(110.0);
    let to_field = text_input(s("to_page").as_str(), dialog.to_page.as_str())
        .on_input_maybe(range_live.then_some(Message::BatchToPage))
        .width(110.0);

    // --- the resume section (only with something to resume) ---
    let resume_section = if dialog.completed > 0 {
        column![
            text(s_fmt("resume_text", &[("n", &num(dialog.completed))]))
                .size(12)
                .color(resume_color(&app.iced_theme())),
            radio(
                s("keep_radio"),
                ResumeChoice::Keep,
                Some(dialog.resume),
                Message::BatchResume,
            ),
            radio(
                s("restart_radio"),
                ResumeChoice::Restart,
                Some(dialog.resume),
                Message::BatchResume,
            ),
        ]
        .spacing(6)
    } else {
        column![]
    };

    // --- section 2: the options ---
    let options = column![
        checkbox(dialog.structure)
            .label(s("structure_chk"))
            .on_toggle(Message::BatchStructure),
        checkbox(dialog.qc)
            .label(s("qc_chk"))
            .on_toggle(Message::BatchQc),
        row![
            text(s("delay_label")),
            text_input(s("delay_label").as_str(), dialog.delay.as_str())
                .on_input(Message::BatchDelay)
                .width(110.0),
            // 3.4.16 (L4140): the unit is a separate label, not the field's
            // suffix — with a suffix it landed under the arrows.
            text(s("delay_suffix").trim().to_string()),
        ]
        .spacing(8),
    ]
    .spacing(6);

    // --- the estimate and the buttons ---
    let estimate = text(s_fmt(
        "estimate",
        &[("count", &num(count)), ("remaining", &num(remaining))],
    ))
    .size(12)
    .color(hint(&app.iced_theme()));

    let buttons = row![
        button(text(s("cancel_plain"))).on_press(Message::BatchCancel),
        button(text(s("start_btn")))
            .on_press(Message::BatchStart)
            .style(primary_button),
    ]
    .spacing(10);

    let body = column![
        text(s("batch_title")).font(crate::view::title_font()),
        section(s("range_section")),
        range_group,
        row![
            text(s("from_page")),
            from_field,
            text(s("to_page")),
            to_field
        ]
        .spacing(8),
        resume_section,
        section(s("options_section")),
        options,
        estimate,
        buttons,
    ]
    .spacing(12);

    // The Qt dialog had `setMinimumWidth(560)` and a scrollable body; iced's
    // `scrollable` is the same answer to a small window.
    modal_panel(body)
}

/// `section_label` (L4051): the bold, muted section heading.
pub(crate) fn section(label: String) -> Element<'static, Message> {
    text(label).font(crate::view::title_font()).size(13).into()
}

fn missing_of(app: &App, total: usize) -> usize {
    app.book
        .as_ref()
        .map(|book| {
            book.job
                .missing_pages(0, total.saturating_sub(1) as i64)
                .len()
        })
        .unwrap_or(total)
}

fn resume_color(theme: &iced::Theme) -> iced::Color {
    // `#8fb0ea` on dark, `#1e40af` on light (L4099).
    match theme {
        iced::Theme::Dark => iced::Color::from_rgb(0.561, 0.690, 0.918),
        _ => iced::Color::from_rgb(0.118, 0.251, 0.686),
    }
}

fn hint(theme: &iced::Theme) -> iced::Color {
    // `lbl_estimate`'s `#a39e93` / `#57534a` (L4151) — `view::hint_color`.
    crate::view::hint_color(theme)
}

/// `btn_start`'s stylesheet (L4171): the accent fill, bold, on both themes.
pub(crate) fn primary_button(theme: &iced::Theme, status: button::Status) -> button::Style {
    let mut style = button::primary(theme, status);
    style.background = Some(iced::Background::from(iced::Color::from_rgb(
        0.118, 0.251, 0.686,
    )));
    style
}

/// A dialog's panel: window-coloured, rounded, and capped at the width Qt asked
/// for, so both dialogs read as cards over the workspace.
fn modal_panel<'a>(body: Column<'a, Message>) -> Element<'a, Message> {
    container(scrollable(container(
        body.padding([20.0, 16.0]).width(560.0),
    )))
    .width(Length::Shrink)
    .max_width(640.0)
    .style(dialog_panel)
    .into()
}

/// The dialog's own panel background — `QPalette.Window` from the theme's
/// palette (L4031), i.e. the window colour rather than a card.
pub(crate) fn dialog_panel(theme: &iced::Theme) -> container::Style {
    let mut style = container::rounded_box(theme);
    style.background = Some(iced::Background::from(theme.palette().background));
    // A shadow, because the scrim under the panel is flat: Qt's dialog window
    // gets its edge from the window manager, and this one gets none.
    style.shadow = iced::Shadow {
        color: iced::Color::from_rgba(0.0, 0.0, 0.0, 0.35),
        offset: iced::Vector::new(0.0, 6.0),
        blur_radius: 18.0,
    };
    style
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `range_0based()` (L4219) for both branches, including the reversed pair.
    #[test]
    fn the_range_is_two_independent_choices() {
        let dialog = BatchDialog::open(10, 0, true);
        assert_eq!(dialog.range, RangeChoice::All);
        assert_eq!(dialog.range_0based(), (0, 9), "the whole book");

        let mut specific = dialog.clone();
        specific.range = RangeChoice::Specific;
        specific.from_page = "3".to_string();
        specific.to_page = "6".to_string();
        assert_eq!(specific.range_0based(), (2, 5));

        // A reversed pair is sorted, not clamped away.
        let mut reversed = specific.clone();
        reversed.from_page = "6".to_string();
        reversed.to_page = "3".to_string();
        assert_eq!(reversed.range_0based(), (2, 5));
    }

    /// The fields clamp to the spin box's range, and a half-typed field falls
    /// back rather than dropping the run.
    #[test]
    fn the_page_fields_clamp_to_the_book() {
        let mut dialog = BatchDialog::open(10, 0, true);
        dialog.range = RangeChoice::Specific;
        dialog.from_page = "0".to_string();
        dialog.to_page = "99".to_string();
        assert_eq!(dialog.range_0based(), (0, 9), "clamped to the book");

        dialog.from_page = String::new();
        assert_eq!(dialog.page_field(&dialog.from_page, 1), 1);
        dialog.from_page = "nonsense".to_string();
        assert_eq!(dialog.page_field(&dialog.from_page, 1), 1);
    }

    /// `wants_restart()` (L4202) is only reachable when there is something to
    /// resume — the radio group does not exist otherwise (L4103).
    #[test]
    fn restart_needs_something_to_restart() {
        let mut dialog = BatchDialog::open(10, 0, true);
        dialog.resume = ResumeChoice::Restart;
        assert!(!dialog.wants_restart(), "a fresh book has no saved run");

        dialog.completed = 4;
        assert!(dialog.wants_restart());
        assert_eq!(dialog.estimate(4), (10, 10), "every page again");

        dialog.resume = ResumeChoice::Keep;
        assert!(!dialog.wants_restart());
        assert_eq!(dialog.estimate(4), (10, 4), "only the missing ones");
    }

    /// `params()` (L4219 + L5848) carries the dialog's choices into the run,
    /// with the delay clamped to the spin box's range.
    #[test]
    fn the_accepted_form_becomes_run_parameters() {
        let mut dialog = BatchDialog::open(10, 3, true);
        dialog.range = RangeChoice::Specific;
        dialog.from_page = "2".to_string();
        dialog.to_page = "5".to_string();
        dialog.qc = false;
        dialog.delay = "99".to_string();

        let params = dialog.params(Some("structure".to_string()));
        assert_eq!((params.start, params.end), (1, 4));
        assert!(!params.qc);
        assert_eq!(params.delay_sec, 30, "clamped to spin_delay's range");
        assert!(!params.restart);
        assert_eq!(params.structure_block.as_deref(), Some("structure"));
    }
}
