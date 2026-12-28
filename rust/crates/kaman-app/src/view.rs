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

use crate::strings::{num, s, s_fmt};
use crate::{App, LangCode, Message};

use iced::alignment::Horizontal;
use iced::widget::space;
use iced::widget::tooltip::Position as TooltipPosition;
use iced::widget::{
    button, checkbox, column, container, pick_list, row, rule, scrollable, text, tooltip,
};
use iced::{Element, Font, Length, Padding, Theme};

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
    hbar(
        app,
        vec![
            text(file).into(),
            space::horizontal().into(),
            button(text(s("settings")))
                .on_press(Message::Settings)
                .into(),
            button(text(s("open_book")))
                .on_press(Message::OpenBook)
                .into(),
        ],
    )
}

fn nav(app: &App) -> Element<'_, Message> {
    // Python: `S("page_label", cur=num(0), total=num(0))`.
    let cur = num(0);
    let total = num(0);
    let page = s_fmt("page_label", &[("cur", &cur), ("total", &total)]);
    // Every button here is `setEnabled(False)` until a book is open (slice 2).
    hbar(
        app,
        vec![
            button(text(s("next_page"))).into(),
            text(page).into(),
            button(text(s("prev_page"))).into(),
            space::horizontal().into(),
            // `btn_copy` carries `copy_tip` in both trees.
            tooltip(
                button(text(s("copy"))),
                text(s("copy_tip")),
                TooltipPosition::Top,
            )
            .into(),
            button(text(s("save"))).into(),
            button(text(s("translate_page"))).into(),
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
    // `btn_view_source` and `chk_reviewed` are disabled until a page shows;
    // a checkbox with no toggle callback is how iced draws that.
    let reviewed = tooltip(
        checkbox(app.reviewed)
            .label(s("reviewed"))
            .on_toggle_maybe(None::<fn(bool) -> Message>),
        text(s("reviewed_tip")),
        TooltipPosition::Top,
    );
    hbar(
        app,
        vec![
            button(text(s("view_source"))).into(),
            reviewed.into(),
            text(app.stats.clone()).into(),
            space::horizontal().into(),
        ],
    )
}

/// A placeholder paragraph filling its panel, standing in for Qt's
/// `QLabel(AlignCenter)` and `QTextEdit(placeholderText)`. `Text`
/// shrink-wraps on its own, so the fill has to come from the container
/// before `align_x` has anything to align within.
fn placeholder(content: String, align: Horizontal) -> Element<'static, Message> {
    container(text(content).align_x(align))
        .width(Length::Fill)
        .padding(14)
        .into()
}

fn workspace(app: &App) -> Element<'_, Message> {
    let rtl = app.rtl();

    // Python shows the page *image* here (a QScrollArea around a QLabel set
    // to AlignCenter) and keeps `txt_source` hidden until "view source".
    // Slice 2 brings the real image; until then the placeholder stands in.
    let page_column = column![
        text(s("page_image_title")).font(title_font()),
        scrollable(placeholder(s("image_placeholder"), Horizontal::Center))
            .width(Length::Fill)
            .height(Length::Fill),
    ]
    .spacing(6)
    .width(Length::Fill);

    // `txt_output` is a read-only QTextEdit, so its placeholder follows the
    // text direction: an fa/ar target right-aligns it. The editable box and
    // the real translation are slice 3.
    let tgt_rtl = matches!(app.tgt_lang.as_str(), "fa" | "ar");
    let align = if tgt_rtl {
        Horizontal::Right
    } else {
        Horizontal::Left
    };
    let translation_column = column![
        text(s("output_title")).font(title_font()),
        scrollable(placeholder(s("output_placeholder"), align))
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
