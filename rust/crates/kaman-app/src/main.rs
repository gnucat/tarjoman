//! Kaman — the iced spike (RUST-REBUILD-PLAN.md §5).
//!
//! The one question M3 turns on: does iced 0.14 + tiny-skia render Persian
//! with Arabic *contextual shaping* and bidi? One window, two paragraphs —
//! a Persian sentence exercising lam-alef, ZWNJ and connected forms, and a
//! mixed-script line exercising bidi — plus a button that flips between
//! `Shaping::Advanced` and `Shaping::Basic` so the difference is visible
//! on screen rather than inferred.
//!
//! iced 0.14 does **not** consult system fonts: the global `FontSystem`
//! starts with only Iced-Icons (and Fira Sans under a feature flag). So the
//! app bundles Vazirmatn (OFL) and registers it as the default font — the
//! same answer will hold on Linux, macOS and Windows, where the available
//! system fonts differ.

use iced::widget::text::Shaping;
use iced::widget::{button, column, text};
use iced::{Element, Font, Size};

/// A Persian paragraph: lam-alef in کتابخانه, ZWNJ in شکل‌دهی and
/// ویراستار, connected forms throughout, Arabic comma/semicolon.
const PERSIAN: &str = "این یک آزمایش برای شکل‌دهی عربی است — \
    کتابخانه، حافظه، تاریخ، ویراستار. شکل‌ها باید به‌درستی \
    به‌هم متصل شوند، نه جدا.";

/// Mixed script and digits: bidi ordering check (Persian, Latin, digits,
/// and an Arabic-Indic digit run).
const BIDI_MIX: &str = "ترکیب ۱۲۳۴۵۶۷۸۹۰ with Latin iced-0.14 \
    و اعداد 12345 — پایان.";

#[derive(Default)]
struct Spike {
    shaping: Shaping,
}

#[derive(Debug, Clone)]
enum Message {
    ToggleShaping,
}

fn update(spike: &mut Spike, message: Message) {
    match message {
        Message::ToggleShaping => {
            spike.shaping = match spike.shaping {
                Shaping::Advanced => Shaping::Basic,
                _ => Shaping::Advanced,
            };
        }
    }
}

fn view(spike: &Spike) -> Element<'_, Message> {
    let shaping_label = match spike.shaping {
        Shaping::Advanced => "shaping: ADVANCED (contextual forms)",
        _ => "shaping: BASIC (no shaping — expect disjoint glyphs)",
    };

    column![
        text(PERSIAN)
            .size(26)
            .line_height(1.8)
            .shaping(spike.shaping),
        text(BIDI_MIX).size(18).shaping(spike.shaping),
        button(shaping_label).on_press(Message::ToggleShaping),
    ]
    .spacing(16)
    .padding(24)
    .into()
}

fn main() -> iced::Result {
    iced::application(Spike::default, update, view)
        .title("Kaman — iced shaping spike")
        .font(include_bytes!("../assets/fonts/Vazirmatn-Regular.ttf"))
        .default_font(Font::with_name("Vazirmatn"))
        .window(iced::window::Settings {
            size: Size::new(760.0, 520.0),
            ..Default::default()
        })
        .run()
}
