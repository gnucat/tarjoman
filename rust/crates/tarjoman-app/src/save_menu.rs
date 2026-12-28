//! The `btn_save` dropdown — a button that opens a three-item menu.
//!
//! Python's save button is not a plain button: `btn_save.setMenu(save_menu)`
//! (L4710) turns a click into a popup with three actions — the current page's
//! TXT, the whole book's Markdown, and the whole book's self-contained HTML
//! — and `QMenu` closes on the next press anywhere or on Escape. iced 0.14
//! has no menu-button widget, so this is a small custom one, modelled on
//! `iced_widget`'s own `Tooltip`: the content (the button) is delegated to
//! through `tree.children[0]`, and the menu itself is an overlay.
//!
//! The menu is `iced_widget`'s `overlay::menu` — the same widget the
//! `pick_list` draws its options with — so the look follows the theme's
//! extended palette (`menu::Catalog::default()`) in both colour schemes.
//! Its width is fixed: the menu measures no paragraphs, and the three labels
//! are bounded strings in all three UI languages, so a fixed 280px covers
//! every locale without a text-measuring API the renderer does not have.
//!
//! Closing works through a transparent full-window backdrop behind the menu
//! (index `0.0`, so it draws under the menu and receives events first): any
//! press or Escape closes the menu. Because the overlay is updated *before*
//! the widget tree and a captured event never reaches it, a press on the
//! button itself toggles the menu exactly once — the backdrop takes the
//! press, the button never sees it.
//!
//! Two concrete types, on purpose. The widget is concrete over [`crate::Message`]
//! because it *constructs* the toggle and select messages itself — a generic
//! `Message` could not name their variants. And it is concrete over the app's
//! renderer (`iced::Renderer`, i.e. tiny-skia) because the menu's `.font()`
//! needs `iced_core::Font: Into<<Renderer as text::Renderer>::Font>`, which is
//! unprovable for an arbitrary renderer, and the content `Element` is tied to
//! the default renderer anyway. Same shape as every built-in widget here.
//!
//! `iced` hides the core traits (`Widget`, `Tree`, `Overlay`, `Layout`,
//! `renderer::Style`, …) behind its `widget` module, so the ones this file
//! implements come from `iced_core` — the same crate version, and the same
//! types `iced` itself resolves to.

use iced::keyboard::key::Named;
use iced::widget::overlay::menu::{self, Catalog as MenuCatalog};
use iced::{
    keyboard, Element, Event, Font, Length, Padding, Rectangle, Renderer, Size, Theme, Vector,
};
use iced_core::layout::{Limits, Node};
use iced_core::mouse;
use iced_core::overlay;
use iced_core::renderer;
use iced_core::text;
use iced_core::widget::tree::{State, Tag};
use iced_core::widget::{Operation, Tree, Widget};
use iced_core::{Clipboard, Layout, Shell};

use crate::{strings, Message};

/// The menu's fixed width in pixels — see the module docs.
const MENU_WIDTH: f32 = 280.0;

/// One entry of the save menu: the index the select handler dispatches on,
/// and the localized label it draws with.
#[derive(Clone)]
pub struct MenuOption {
    /// `0` = current page (TXT), `1` = whole book (Markdown), `2` = whole
    /// book with images (HTML) — the order of Python's `save_menu` actions.
    pub index: usize,
    pub label: String,
}

impl std::fmt::Display for MenuOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label)
    }
}

/// The three menu entries, in Python's `save_menu` order, localized.
///
/// Built fresh on every view: the labels follow the UI language, and a
/// rebuild after `set_ui_lang` has to show the new ones.
pub fn options() -> Vec<MenuOption> {
    [
        ("save_page_act", 0),
        ("save_md_act", 1),
        ("save_html_act", 2),
    ]
    .into_iter()
    .map(|(key, index)| MenuOption {
        index,
        label: strings::s(key),
    })
    .collect()
}

/// The menu's own state, kept in the widget tree across view rebuilds:
/// the `pick_list`-style menu keeps an internal widget tree and a hover
/// index, and both have to survive the rebuild that a toggle triggers.
pub struct MenuButtonState {
    pub menu: menu::State,
    pub hovered: Option<usize>,
    /// The menu's style class. `menu::Menu::new` takes it *by reference*, and
    /// the overlay it returns borrows that reference — so the class has to
    /// outlive the `overlay()` call, which a local cannot. The widget tree is
    /// the only thing that does: it is reconciled across frames, and the
    /// overlay the runtime holds is only ever used within one. `'static`.
    /// boxed `fn` item, so the field satisfies `State::new`'s bound.
    pub class: menu::StyleFn<'static, Theme>,
}

impl Default for MenuButtonState {
    fn default() -> Self {
        Self {
            menu: menu::State::default(),
            hovered: None,
            class: <Theme as MenuCatalog>::default(),
        }
    }
}

/// A button whose click opens [`options`] as an overlay menu.
///
/// `content` is the button itself — already carrying its `on_press` (the
/// toggle) or not (the disabled state) — and is laid out, drawn and updated
/// exactly as a bare widget would be; everything here is the popup.
pub struct MenuButton<'a> {
    pub content: Element<'a, Message>,
    /// Whether the menu is up. Owned by the app (`App::save_menu`), passed
    /// in per frame — the widget holds no state of its own beyond the tree.
    pub open: bool,
    pub options: Vec<MenuOption>,
}

impl<'a> MenuButton<'a> {
    pub fn new(content: Element<'a, Message>, open: bool, options: Vec<MenuOption>) -> Self {
        Self {
            content,
            open,
            options,
        }
    }
}

impl Widget<Message, Theme, Renderer> for MenuButton<'_> {
    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(&[self.content.as_widget()]);
    }

    fn state(&self) -> State {
        State::new(MenuButtonState::default())
    }

    fn tag(&self) -> Tag {
        Tag::of::<MenuButtonState>()
    }

    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }

    fn size_hint(&self) -> Size<Length> {
        self.content.as_widget().size_hint()
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &Limits) -> Node {
        self.content
            .as_widget_mut()
            .layout(&mut tree.children[0], renderer, limits)
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        self.content.as_widget_mut().update(
            &mut tree.children[0],
            event,
            layout,
            cursor,
            renderer,
            clipboard,
            shell,
            viewport,
        );
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        self.content.as_widget().mouse_interaction(
            &tree.children[0],
            layout,
            cursor,
            viewport,
            renderer,
        )
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        self.content.as_widget().draw(
            &tree.children[0],
            renderer,
            theme,
            style,
            layout,
            cursor,
            viewport,
        );
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        _renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        if !self.open {
            return None;
        }

        let state = tree.state.downcast_mut::<MenuButtonState>();
        // The class lives in the tree state, not here: the overlay below
        // borrows it, and a local would die before the runtime is done with
        // the overlay. The three fields are disjoint, so the shared borrow of
        // `class` alongside the mutable ones of `menu`/`hovered` is fine.
        let menu = menu::Menu::new(
            &mut state.menu,
            &self.options,
            &mut state.hovered,
            |option| Message::SaveMenuSelect(option.index),
            None,
            &state.class,
        )
        .width(MENU_WIDTH)
        .padding(Padding::new(6.0))
        .font(Font::with_name(crate::FONT_FAMILY))
        .text_shaping(text::Shaping::Advanced);

        // The menu's own overlay, then the backdrop *under* it: a `Group`
        // sorts children by `index()`, and the backdrop's is `0.0`.
        let menu_overlay = menu.overlay(
            layout.position() + translation,
            *viewport,
            layout.bounds().height,
            Length::Shrink,
        );

        Some(
            overlay::Group::with_children(vec![
                overlay::Element::new(Box::new(MenuBackdrop)),
                menu_overlay,
            ])
            .overlay(),
        )
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        operation.container(None, layout.bounds());
        operation.traverse(&mut |operation| {
            self.content.as_widget_mut().operate(
                &mut tree.children[0],
                layout,
                renderer,
                operation,
            );
        });
    }
}

impl<'a> From<MenuButton<'a>> for Element<'a, Message> {
    fn from(menu_button: MenuButton<'a>) -> Self {
        Element::new(menu_button)
    }
}

/// The full-window layer that closes the menu: any press, or Escape, toggles
/// it shut. Transparent — it exists to catch events, not to be seen.
struct MenuBackdrop;

impl overlay::Overlay<Message, Theme, Renderer> for MenuBackdrop {
    fn layout(&mut self, _renderer: &Renderer, bounds: Size) -> Node {
        Node::with_children(bounds, Vec::new())
    }

    fn draw(
        &self,
        _renderer: &mut Renderer,
        _theme: &Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
    ) {
        // Nothing: the layer is invisible, and the menu draws over it.
    }

    fn update(
        &mut self,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
    ) {
        let pressed = matches!(
            event,
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left))
        );
        let escaped = matches!(
            event,
            Event::Keyboard(keyboard::Event::KeyPressed {
                key: keyboard::Key::Named(Named::Escape),
                ..
            })
        );
        if (pressed && cursor.is_over(layout.bounds())) || escaped {
            shell.publish(Message::SaveMenuToggle);
            shell.capture_event();
        }
    }

    fn index(&self) -> f32 {
        // Under the menu: a `Group` draws (and updates) children in index
        // order, so the backdrop gets the event before the menu's own list.
        0.0
    }
}
