//! The window body: the bars and the workspace, ported from
//! `ModernTranslatorApp.init_ui` in `translator_app_v3.py` (L4655+).
//!
//! Python gets global RTL from `QApplication.setLayoutDirection`, and Qt
//! mirrors every horizontal layout with it — including the workspace, where
//! the first item of the row (the page column) lands on the right. iced has
//! no layout direction, so [`hbar`] reverses a row's children and
//! [`workspace`] swaps the two columns; each reads [`App::rtl`], the way each
//! Qt frame reads the direction the application set.
//!
//! Disabled buttons are buttons without `on_press`, exactly where Python calls
//! `setEnabled(False)`; the status and progress bars appear with the workers
//! in slice 3 and are absent here.

use crate::book::PageBody;
use crate::strings::{s, s_fmt};
use crate::{App, LangCode, Message};

use iced::alignment::Horizontal;
use iced::widget::image::{Handle, Image};
use iced::widget::space;
use iced::widget::tooltip::Position as TooltipPosition;
use iced::widget::{
    button, checkbox, column, container, pick_list, row, rule, scrollable, text, tooltip,
};
use iced::{Element, Font, Length, Padding, Theme};

/// `main_layout.setContentsMargins` / the panel padding — the room a rendered
/// page keeps inside its scroll area, matching Qt's `QScrollArea` widget
/// margins closely enough that the page is not flush to the frame.
const PANEL_PADDING: Padding = Padding {
    top: 8.0,
    right: 8.0,
    bottom: 8.0,
    left: 8.0,
};

/// `main_layout.setContentsMargins(16, 14, 16, 14)`.
const MARGINS: Padding = Padding {
    top: 14.0,
    right: 16.0,
    bottom: 14.0,
    left: 16.0,
};

/// `QFrame#bar { padding: 2px 2px 10px; }` — Qt's shorthand is
/// top/right/bottom/left.
const BAR_PADDING: Padding = Padding {
    top: 2.0,
    right: 2.0,
    bottom: 10.0,
    left: 2.0,
};

pub fn view(app: &App) -> Element<'_, Message> {
    column![
        header(app),
        nav(app),
        lang_bar(app),
        review_bar(app),
        workspace(app),
    ]
    .spacing(10)
    .padding(MARGINS)
    .height(Length::Fill)
    .into()
}

/// The hairline under a tool bar: `#37362c` on dark, `#c4b998` on light.
fn hairline(theme: &Theme) -> iced::Color {
    match theme {
        Theme::Dark => iced::Color::from_rgb(0.216, 0.212, 0.173),
        _ => iced::Color::from_rgb(0.769, 0.725, 0.596),
    }
}

/// The muted colour of `lbl_lang_hint` (`#a39e93` on dark, `#57534a` on
/// light).
fn hint_color(theme: &Theme) -> iced::Color {
    match theme {
        Theme::Dark => iced::Color::from_rgb(0.639, 0.620, 0.576),
        _ => iced::Color::from_rgb(0.341, 0.325, 0.290),
    }
}

/// Python's `font-weight: bold` on `lbl_page_title` and `lbl_output_title`
/// (`init_ui`). The bundled family is kept so the bold face is the bundled
/// one, not a system fallback.
fn title_font() -> Font {
    Font {
        weight: iced::font::Weight::Bold,
        ..Font::with_name(crate::FONT_FAMILY)
    }
}

/// One of Python's `objectName("bar")` frames. The stylesheet makes a frame
/// transparent (`QFrame { background: transparent; }`) and gives a bar a
/// hairline underneath it, so the tool rows read as bands divided by a
/// hairline — not as floating cards. The hairline sits below the bar's own
/// padding, matching `QFrame#bar { border-bottom: …; padding: 2px 2px 10px; }`.
fn hbar<'a>(app: &App, children: Vec<Element<'a, Message>>) -> Element<'a, Message> {
    // Qt RTL lays a horizontal box out right-to-left; reversing the child
    // order is the same mirroring, done by hand.
    let ordered: Vec<Element<'a, Message>> = if app.rtl() {
        children.into_iter().rev().collect()
    } else {
        children
    };
    let mut bar = row![];
    for child in ordered {
        bar = bar.push(child);
    }
    container(column![
        container(bar).padding(BAR_PADDING),
        rule::horizontal(1.0).style(move |theme| rule::Style {
            color: hairline(theme),
            ..rule::default(theme)
        }),
    ])
    .into()
}

fn header(app: &App) -> Element<'_, Message> {
    let file = app
        .file_name
        .as_deref()
        .map(String::from)
        .unwrap_or_else(|| s("no_file"));
    // `set_busy` disables `btn_open` and `btn_settings` while a translation
    // runs; `btn_open` stays live otherwise, book or no book.
    let locked = app.busy;
    hbar(
        app,
        vec![
            text(file).into(),
            space::horizontal().into(),
            actionable(button(text(s("settings"))), Message::Settings, locked).into(),
            actionable(button(text(s("open_book"))), Message::OpenBook, locked).into(),
        ],
    )
}

/// A button with `on_press` unless `locked` — iced's way of drawing
/// `setEnabled(False)`. The closure form is what `Button::on_press` takes, so
/// the enabled case is the same widget with a message attached.
fn actionable<Message>(
    button: button::Button<Message>,
    message: Message,
    locked: bool,
) -> button::Button<Message> {
    if locked {
        button
    } else {
        button.on_press(message)
    }
}

fn nav(app: &App) -> Element<'_, Message> {
    let has_book = app.book.is_some();
    // `lbl_page` is filled by `refresh`; with no book it is the empty string
    // Python's `refresh_current_page` left behind (`if not self.doc: return`).
    let page = if app.page_label.is_empty() {
        s_fmt(
            "page_label",
            &[
                ("cur", &crate::strings::num(0)),
                ("total", &crate::strings::num(0)),
            ],
        )
    } else {
        app.page_label.clone()
    };

    // `_sync_nav_buttons` (L5604): prev is live past page 0, next before the
    // last page — and `set_busy` locks both while a single-page translation
    // runs (`lock_navigation=True`).
    let nav_locked = app.busy || !has_book;
    let prev = app
        .book
        .as_ref()
        .map(|book| book.can_prev())
        .unwrap_or(false);
    let next = app
        .book
        .as_ref()
        .map(|book| book.can_next())
        .unwrap_or(false);

    // `btn_copy` is enabled only once this page has a translation
    // (`refresh_current_page`, L5594), and `set_busy` turns it off while a
    // translation runs (L5684).
    let copy_live = has_book && !app.busy && app.translation_enabled();

    hbar(
        app,
        vec![
            actionable(
                button(text(s("next_page"))),
                Message::NextPage,
                nav_locked || !next,
            )
            .into(),
            text(page).into(),
            actionable(
                button(text(s("prev_page"))),
                Message::PrevPage,
                nav_locked || !prev,
            )
            .into(),
            space::horizontal().into(),
            // `btn_copy` carries `copy_tip` in both trees.
            tooltip(
                actionable(
                    button(text(s("copy"))),
                    Message::Copy(app.translation.clone()),
                    copy_live,
                ),
                text(s("copy_tip")),
                TooltipPosition::Top,
            )
            .into(),
            // `btn_save` is slice 7 (export); `btn_batch` is slice 4.
            button(text(s("save"))).into(),
            actionable(
                button(text(s("translate_page"))),
                Message::TranslatePage,
                app.busy || !has_book,
            )
            .into(),
            button(text(s("translate_book"))).into(),
        ],
    )
}

fn lang_bar(app: &App) -> Element<'_, Message> {
    // The options are the languages themselves; `LangCode` draws each as its
    // localized name, and a selection comes back carrying the code.
    let options: Vec<LangCode> = crate::LANG_CODES
        .iter()
        .map(|code| LangCode((*code).to_string()))
        .collect();
    let hint = text(s("lang_hint"))
        .size(12)
        .color(hint_color(&app.iced_theme()));
    hbar(
        app,
        vec![
            text(s("src_lang")).into(),
            pick_list(
                options.clone(),
                Some(LangCode(app.src_lang.clone())),
                Message::SrcLang,
            )
            .into(),
            // `lang_layout.addSpacing(20)` between the two language groups.
            space::horizontal().width(20).into(),
            text(s("tgt_lang")).into(),
            pick_list(
                options,
                Some(LangCode(app.tgt_lang.clone())),
                Message::TgtLang,
            )
            .into(),
            space::horizontal().width(20).into(),
            hint.into(),
            space::horizontal().into(),
        ],
    )
}

fn review_bar(app: &App) -> Element<'_, Message> {
    // `toggle_view` (L5648) relabelled the button to `view_image` while the
    // source was showing, and `set_busy` disabled it along with the checkbox.
    let view_button = if app.view_source {
        actionable(
            button(text(s("view_image"))),
            Message::ViewSource,
            app.busy || app.book.is_none(),
        )
    } else {
        actionable(
            button(text(s("view_source"))),
            Message::ViewSource,
            app.busy || app.book.is_none(),
        )
    };

    // `chk_reviewed` is enabled only once the page has a translation
    // (`refresh_current_page`, L5602); a checkbox with no toggle callback is
    // how iced draws `setEnabled(False)`.
    let review_live = app.book.is_some() && !app.busy && app.translation_enabled();
    let reviewed = tooltip(
        if review_live {
            checkbox(app.reviewed)
                .label(s("reviewed"))
                .on_toggle(Message::Reviewed)
        } else {
            checkbox(app.reviewed)
                .label(s("reviewed"))
                .on_toggle_maybe(None::<fn(bool) -> Message>)
        },
        text(s("reviewed_tip")),
        TooltipPosition::Top,
    );

    hbar(
        app,
        vec![
            view_button.into(),
            reviewed.into(),
            space::horizontal().into(),
            text(app.stats.clone()).into(),
        ],
    )
}

/// A paragraph filling its panel, standing in for Qt's `QLabel(AlignCenter)`
/// and `QTextEdit(placeholderText)`. `Text` shrink-wraps on its own, so the
/// fill has to come from the container before `align_x` has anything to align
/// within.
///
/// `align` is unused: the alignment is carried by the `Text` that is put
/// *inside* this container, and re-stating it here would only suggest the
/// container aligns anything.
fn filled(content: Element<'static, Message>, _align: Horizontal) -> Element<'static, Message> {
    container(content)
        .width(Length::Fill)
        .padding(PANEL_PADDING)
        .into()
}

/// `txt_source`'s body — a scrollable read-only panel, exactly where Qt kept
/// `txt_source` inside `scroll_area`.
fn source_panel(app: &App) -> Element<'_, Message> {
    match &app.page_body {
        // `extract_page_text` produced text (or an error message, which the
        // same panel showed). Left-aligned in LTR, right in RTL: Python's
        // `txt_source` followed the page's own direction, and the UI language
        // is what the port reads for it.
        PageBody::Text(content) => {
            let align = if app.rtl() {
                Horizontal::Right
            } else {
                Horizontal::Left
            };
            filled(text(content.clone()).align_x(align).into(), align)
        }
        // `lbl_image_viewer`'s pixmap: encoded PNG bytes, decoded lazily by
        // the renderer. Python centred it in the scroll area; so does
        // `ContentFit::Center` inside a full-width container.
        PageBody::Image(bytes) => filled(
            container(Image::new(Handle::from_bytes(bytes.clone())).width(Length::Shrink))
                .width(Length::Fill)
                .center_x(Length::Fill)
                .into(),
            Horizontal::Center,
        ),
    }
}

fn workspace(app: &App) -> Element<'_, Message> {
    let rtl = app.rtl();

    // `toggle_view` (L5648) swapped the panel title between
    // `page_image_title` and `page_text_title` along with the button label.
    let page_title = if app.view_source {
        s("page_text_title")
    } else {
        s("page_image_title")
    };

    let page_column = column![
        text(page_title).font(title_font()),
        scrollable(source_panel(app))
            .width(Length::Fill)
            .height(Length::Fill),
    ]
    .spacing(6)
    .width(Length::Fill);

    // `txt_output` is a read-only QTextEdit, so its alignment follows the
    // target's direction: an fa/ar target right-aligns it. While a translation
    // is preparing the panel is empty (`txt_output.clear()`), which is what
    // `click_translate`'s placeholder stands in for.
    let tgt_rtl = matches!(app.tgt_lang.as_str(), "fa" | "ar");
    let align = if tgt_rtl {
        Horizontal::Right
    } else {
        Horizontal::Left
    };
    let body = if app.translation.trim().is_empty() {
        text(s("output_placeholder")).align_x(align)
    } else {
        text(app.translation.clone()).align_x(align)
    };
    let translation_column = column![
        text(s("output_title")).font(title_font()),
        scrollable(filled(body.into(), align))
            .width(Length::Fill)
            .height(Length::Fill),
    ]
    .spacing(6)
    .width(Length::Fill);

    // Python's comment: "the source page panel on the right, the translation
    // panel on the left — in RTL the first item of a horizontal layout sits
    // on the right". In iced the first item of a row is always on the left,
    // so the order is swapped when the UI mirrors.
    let workspace = if rtl {
        row![translation_column, page_column]
    } else {
        row![page_column, translation_column]
    };
    workspace
        .spacing(12)
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}
