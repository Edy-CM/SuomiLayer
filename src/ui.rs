//! The overlay panel: recognised words, word details, audio and Anki buttons.

use crate::anki::{self, Added, Known};
use crate::audio::{self, Audio};
use crate::capture;
use crate::config::Config;
use crate::dict::{self, Entry};
use crate::selector;
use crate::text::{self, Line};
use crate::translate;
use gtk4::prelude::*;
use gtk4::{
    Align, Application, ApplicationWindow, Box as GtkBox, Button, EventControllerKey, FlowBox,
    Label, Orientation, PolicyType, ScrolledWindow, SearchEntry, gdk, gio, glib,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Duration;

const CSS: &str = r#"
window { background: transparent; }
.panel {
  background: rgba(22, 24, 32, 0.93);
  color: #e8e8ee;
  border-radius: 14px;
  border: 1px solid rgba(255,255,255,0.08);
  padding: 12px 14px;
}
.title { font-weight: 700; font-size: 15px; color: #8fb4ff; }
.grip { color: #6c7290; font-size: 15px; }
.handle:hover .grip, .handle:hover .title { color: #c9d7ff; }
window.selector { background: black; }
.hint {
  background: rgba(22, 24, 32, 0.93); color: #e8e8ee; border-radius: 999px;
  padding: 9px 20px; font-size: 14px; border: 1px solid rgba(255,255,255,0.12);
}
.word.known { background: rgba(63,143,90,0.35); }
.word.known:hover { background: rgba(63,143,90,0.6); }
.word.selected.known { background: #4b6fd6; }
.word.unsure { border-bottom: 2px dotted #e0b060; }
.status { font-size: 12px; color: #a0a4b8; }
.status.error { color: #ff8f8f; }
.source { font-size: 12px; color: #9a9eb2; font-style: italic; }
.source.translated { font-size: 14px; font-style: normal; color: #e8e8ee; }
.word {
  padding: 2px 9px; min-height: 0; border-radius: 999px;
  background: rgba(255,255,255,0.07); color: #e8e8ee; border: none; box-shadow: none;
}
.word:hover { background: rgba(143,180,255,0.25); }
.word.selected { background: #4b6fd6; color: white; }
.headword { font-size: 26px; font-weight: 700; }
.forms { color: #c3b2ff; font-style: italic; }
.ipa { font-family: serif; font-size: 15px; color: #a0a4b8; }
.meaning { font-size: 14px; }
.action { padding: 4px 10px; }
.action.suggested { background: #3f8f5a; color: white; }
searchentry { min-height: 28px; }
"#;

#[derive(Default)]
struct State {
    /// Screen area chosen with `select`; `capture` reuses it.
    region: Option<String>,
    lines: Vec<Line>,
    /// (Finnish, English) sentences, once translated.
    translations: Vec<(String, String)>,
    /// Word currently shown, the line it came from, and its entry if found.
    word: Option<String>,
    context: Option<String>,
    entry: Option<Entry>,
    lookups: HashMap<String, Option<Entry>>,
    audio: HashMap<String, Audio>,
    word_buttons: Vec<(String, Button)>,
    /// Words that already have an Anki card, as of the last check.
    known: Known,
    /// Saved top-left corner of the panel; None = default top-right.
    pos: Option<(i32, i32)>,
    /// While dragging: where the pointer grabbed the panel, relative to the
    /// panel's top-left corner.
    grab: Option<(f64, f64)>,
    /// Last box drawn in the picker, in the monitor's logical pixels.
    last_box: Option<selector::Rect>,
}

pub struct Overlay {
    config: Config,
    window: ApplicationWindow,
    status: Label,
    search: SearchEntry,
    source: Label,
    translate: Button,
    words: FlowBox,
    detail: GtkBox,
    headword: Label,
    forms: Label,
    ipa: Label,
    meaning: Label,
    play: Button,
    anki: Button,
    scroller: ScrolledWindow,
    /// A card is being added right now.
    adding: Cell<bool>,
    /// The area picker is open.
    selecting: Cell<bool>,
    state: RefCell<State>,
}

/// Runs blocking work on a worker thread and awaits its result.
async fn background<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    gio::spawn_blocking(work)
        .await
        .expect("worker thread panicked")
}

fn label(class: &str) -> Label {
    let l = Label::builder()
        .xalign(0.0)
        .wrap(true)
        .selectable(false)
        .build();
    l.add_css_class(class);
    l
}

/// Makes the window a transparent sheet over the whole monitor, above
/// everything. Only the panel inside it takes clicks (see `settle`).
///
/// A small window moved around by its margins would be the obvious choice,
/// but then pointer positions shift with the window while dragging it. Here
/// the window stays still and the panel moves inside.
#[cfg(feature = "layer-shell")]
fn make_overlay(window: &ApplicationWindow) {
    use gtk4_layer_shell::{Edge, KeyboardMode, Layer, LayerShell};
    window.init_layer_shell();
    window.set_namespace(Some("finnish-overlay"));
    window.set_layer(Layer::Overlay);
    window.set_exclusive_zone(-1);
    // Keyboard focus only when the panel is clicked, so the game keeps it.
    window.set_keyboard_mode(KeyboardMode::OnDemand);
    for edge in [Edge::Top, Edge::Right, Edge::Bottom, Edge::Left] {
        window.set_anchor(edge, true);
    }
}

#[cfg(not(feature = "layer-shell"))]
fn make_overlay(window: &ApplicationWindow) {
    window.set_default_size(900, 800);
}

const PANEL_WIDTH: i32 = 440;
const DEFAULT_TOP: i32 = 40;
const DEFAULT_RIGHT: i32 = 24;

fn position_file() -> std::path::PathBuf {
    dirs::state_dir()
        .unwrap_or_else(crate::config::cache_dir)
        .join("finnish-overlay")
        .join("position")
}

fn load_position() -> Option<(i32, i32)> {
    let text = std::fs::read_to_string(position_file()).ok()?;
    let mut parts = text.split_whitespace().map(|n| n.parse::<i32>().ok());
    Some((parts.next()??, parts.next()??))
}

fn save_position((x, y): (i32, i32)) {
    let file = position_file();
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(file, format!("{x} {y}\n"));
}

pub fn load_css() {
    let provider = gtk4::CssProvider::new();
    provider.load_from_string(CSS);
    if let Some(display) = gdk::Display::default() {
        gtk4::style_context_add_provider_for_display(
            &display,
            &provider,
            gtk4::STYLE_PROVIDER_PRIORITY_APPLICATION,
        );
    }
}

impl Overlay {
    pub fn new(app: &Application) -> Rc<Self> {
        let window = ApplicationWindow::builder()
            .application(app)
            .title("Finnish overlay")
            .build();
        let saved_pos = load_position();
        make_overlay(&window);

        let panel = GtkBox::new(Orientation::Vertical, 8);
        panel.add_css_class("panel");
        panel.set_size_request(PANEL_WIDTH, -1);

        // Header: title, manual search, close.
        let header = GtkBox::new(Orientation::Horizontal, 8);
        // Drag handle: grab "⠿ suomi" to move the panel.
        let handle = GtkBox::new(Orientation::Horizontal, 4);
        handle.add_css_class("handle");
        handle.set_cursor_from_name(Some("grab"));
        handle.set_tooltip_text(Some("Drag to move"));
        let grip = Label::new(Some("⠿"));
        grip.add_css_class("grip");
        let title = Label::new(Some("suomi"));
        title.add_css_class("title");
        handle.append(&grip);
        handle.append(&title);
        let search = SearchEntry::builder()
            .placeholder_text("Type a word or sentence")
            .hexpand(true)
            .build();
        let close = Button::with_label("✕");
        close.add_css_class("flat");
        close.set_tooltip_text(Some("Hide (Esc)"));
        header.append(&handle);
        header.append(&search);
        header.append(&close);

        let status = label("status");
        status.set_text("Select a screen area to read text from it.");

        let source = label("source");
        source.set_selectable(true);
        source.set_visible(false);
        let translate = Button::with_label("Käännä · Translate");
        translate.add_css_class("action");
        translate.set_tooltip_text(Some("Translate the text into English"));
        translate.set_halign(Align::Start);
        translate.set_visible(false);

        let words = FlowBox::builder()
            .selection_mode(gtk4::SelectionMode::None)
            .max_children_per_line(30)
            .row_spacing(4)
            .column_spacing(4)
            .homogeneous(false)
            .build();

        // Word details.
        let detail = GtkBox::new(Orientation::Vertical, 4);
        detail.set_visible(false);
        let headword = label("headword");
        headword.set_selectable(true);
        let forms = label("forms");
        let ipa = label("ipa");
        let meaning = label("meaning");
        meaning.set_selectable(true);

        let actions = GtkBox::new(Orientation::Horizontal, 6);
        actions.set_margin_top(6);
        let play = Button::with_label("▶ Kuuntele");
        play.set_tooltip_text(Some("Play pronunciation"));
        let anki = Button::with_label("＋ Anki");
        anki.add_css_class("suggested");
        anki.set_tooltip_text(Some("Add this word to Anki"));
        let wiki = Button::with_label("Wiktionary ↗");
        for b in [&play, &anki, &wiki] {
            b.add_css_class("action");
            actions.append(b);
        }
        detail.append(&gtk4::Separator::new(Orientation::Horizontal));
        detail.append(&headword);
        detail.append(&forms);
        detail.append(&ipa);
        detail.append(&meaning);
        detail.append(&actions);

        panel.append(&header);
        panel.append(&status);
        panel.append(&source);
        panel.append(&translate);
        panel.append(&words);
        panel.append(&detail);

        let scroller = ScrolledWindow::builder()
            .hscrollbar_policy(PolicyType::Never)
            .propagate_natural_height(true)
            .max_content_height(760)
            .halign(Align::Start)
            .valign(Align::Start)
            .child(&panel)
            .build();
        window.set_child(Some(&scroller));

        let overlay = Rc::new(Self {
            config: Config::load(),
            window,
            status,
            search,
            source,
            translate,
            words,
            detail,
            headword,
            forms,
            ipa,
            meaning,
            play,
            anki,
            scroller,
            adding: Cell::new(false),
            selecting: Cell::new(false),
            state: RefCell::new(State {
                pos: saved_pos,
                ..State::default()
            }),
        });

        let drag = gtk4::GestureDrag::new();
        let weak = Rc::downgrade(&overlay);
        drag.connect_drag_begin(move |gesture, x, y| {
            if let (Some(o), Some(widget)) = (weak.upgrade(), gesture.widget()) {
                o.begin_drag(&widget, x, y);
            }
        });
        let weak = Rc::downgrade(&overlay);
        drag.connect_drag_update(move |gesture, dx, dy| {
            let (Some(o), Some(widget), Some((x, y))) =
                (weak.upgrade(), gesture.widget(), gesture.start_point())
            else {
                return;
            };
            // The pointer relative to the header, converted to the window.
            let point = gtk4::graphene::Point::new((x + dx) as f32, (y + dy) as f32);
            if let Some(p) = widget.compute_point(&o.window, &point) {
                o.drag_to(p.x() as f64, p.y() as f64);
            }
        });
        let weak = Rc::downgrade(&overlay);
        drag.connect_drag_end(move |_, _, _| {
            if let Some(o) = weak.upgrade() {
                o.end_drag();
            }
        });
        header.add_controller(drag);

        // Re-check the panel's place whenever its size may have changed.
        let weak = Rc::downgrade(&overlay);
        overlay.window.connect_realize(move |w| {
            let weak = weak.clone();
            if let Some(surface) = w.surface() {
                surface.connect_layout(move |_, _, _| {
                    if let Some(o) = weak.upgrade() {
                        o.settle();
                    }
                });
            }
        });

        // Signals hold weak references so the closures don't keep a cycle.
        let weak = Rc::downgrade(&overlay);
        close.connect_clicked(move |_| {
            if let Some(o) = weak.upgrade() {
                o.hide();
            }
        });
        let weak = Rc::downgrade(&overlay);
        overlay.search.connect_activate(move |entry| {
            let word = entry.text().trim().to_string();
            match weak.upgrade() {
                Some(o) if word.contains(char::is_whitespace) => o.translate_text(&word),
                Some(o) if !word.is_empty() => o.lookup(word, None),
                _ => {}
            }
        });
        let weak = Rc::downgrade(&overlay);
        overlay.translate.connect_clicked(move |_| {
            if let Some(o) = weak.upgrade() {
                o.translate();
            }
        });
        let weak = Rc::downgrade(&overlay);
        overlay.play.connect_clicked(move |_| {
            if let Some(o) = weak.upgrade() {
                o.play();
            }
        });
        let weak = Rc::downgrade(&overlay);
        overlay.anki.connect_clicked(move |_| {
            if let Some(o) = weak.upgrade() {
                o.add_to_anki();
            }
        });
        let weak = Rc::downgrade(&overlay);
        wiki.connect_clicked(move |_| {
            if let Some(o) = weak.upgrade() {
                o.open_wiktionary();
            }
        });
        let keys = EventControllerKey::new();
        let weak = Rc::downgrade(&overlay);
        keys.connect_key_pressed(move |_, key, _, _| {
            if key == gdk::Key::Escape
                && let Some(o) = weak.upgrade()
            {
                o.hide();
                return glib::Propagation::Stop;
            }
            glib::Propagation::Proceed
        });
        overlay.window.add_controller(keys);

        overlay
    }

    // ---- moving the panel -----------------------------------------------

    fn begin_drag(&self, header: &gtk4::Widget, x: f64, y: f64) {
        let point = gtk4::graphene::Point::new(x as f32, y as f32);
        if let Some(p) = header.compute_point(&self.scroller, &point) {
            self.state.borrow_mut().grab = Some((p.x() as f64, p.y() as f64));
        }
    }

    /// Moves the panel so the grabbed point is at (x, y) in the window.
    fn drag_to(&self, x: f64, y: f64) {
        {
            let mut state = self.state.borrow_mut();
            let Some((gx, gy)) = state.grab else { return };
            let max_x = (self.window.width() - self.scroller.width()).max(0);
            let max_y = (self.window.height() - self.scroller.height()).max(0);
            state.pos = Some((
                ((x - gx).round() as i32).clamp(0, max_x),
                ((y - gy).round() as i32).clamp(0, max_y),
            ));
        }
        self.settle();
    }

    fn end_drag(&self) {
        let mut state = self.state.borrow_mut();
        if state.grab.take().is_some()
            && let Some(pos) = state.pos
        {
            save_position(pos);
        }
    }

    /// Puts the panel at its saved position, shifted if needed so all of it
    /// is on screen, and lets clicks outside it reach the app underneath.
    fn settle(&self) {
        let (width, height) = (self.window.width(), self.window.height());
        if width <= 1 || height <= 1 {
            return;
        }
        let (_, panel_width, _, _) = self.scroller.measure(Orientation::Horizontal, -1);
        let (_, panel_height, _, _) = self.scroller.measure(Orientation::Vertical, panel_width);
        // measure() includes the current margins; take them out.
        let panel_width = panel_width - self.scroller.margin_start();
        let panel_height = panel_height - self.scroller.margin_top();
        let (x, y) = self
            .state
            .borrow()
            .pos
            .unwrap_or((width - DEFAULT_RIGHT - panel_width, DEFAULT_TOP));
        let x = x.min(width - panel_width).max(0);
        let y = y.min(height - panel_height).max(0);
        if self.scroller.margin_start() != x {
            self.scroller.set_margin_start(x);
        }
        if self.scroller.margin_top() != y {
            self.scroller.set_margin_top(y);
        }
        if cfg!(feature = "layer-shell")
            && let Some(surface) = self.window.surface()
        {
            let area = gtk4::cairo::RectangleInt::new(x, y, panel_width, panel_height);
            surface.set_input_region(Some(&gtk4::cairo::Region::create_rectangle(&area)));
        }
    }

    // ---- visibility -------------------------------------------------------

    pub fn show(&self) {
        self.window.present();
    }

    pub fn hide(&self) {
        self.window.set_visible(false);
    }

    pub fn toggle(&self) {
        if self.window.is_visible() {
            self.hide();
        } else {
            self.show();
        }
    }

    fn set_status(&self, text: &str, error: bool) {
        self.status.set_text(text);
        if error {
            self.status.add_css_class("error");
        } else {
            self.status.remove_css_class("error");
        }
    }

    // ---- capture ----------------------------------------------------------

    /// Lets the user pick a screen area, remembers it, and reads it.
    pub fn select(self: &Rc<Self>) {
        // A second key press while the picker is open shouldn't stack another.
        if self.selecting.replace(true) {
            return;
        }
        let this = self.clone();
        glib::spawn_future_local(async move {
            if let Err(e) = this.select_now().await {
                this.set_status(&e, true);
                this.show();
            }
            this.selecting.set(false);
        });
    }

    async fn select_now(self: &Rc<Self>) -> Result<(), String> {
        let was_visible = self.hide_for_screenshot().await;
        let Some(output) = background(capture::focused_output).await else {
            // Not niri: fall back to slurp.
            if let Some(region) = background(capture::select_region).await? {
                self.state.borrow_mut().region = Some(region);
                self.capture_now().await;
            }
            return Ok(());
        };

        let monitor = gdk::Display::default().and_then(|d| {
            d.monitors()
                .iter::<gdk::Monitor>()
                .flatten()
                .find(|m| m.connector().as_deref() == Some(output.name.as_str()))
        });
        let target = output.clone();
        let screenshot = background(move || capture::screenshot_output(&target)).await?;
        let app = self
            .window
            .application()
            .ok_or("the app is shutting down")?;
        let previous = self.state.borrow().last_box;
        let Some(selection) = selector::pick(&app, &screenshot, monitor.as_ref(), previous).await?
        else {
            if was_visible {
                self.show();
            }
            return Ok(());
        };

        let (x, y, w, h) = selection.logical;
        {
            let mut state = self.state.borrow_mut();
            state.last_box = Some(selection.logical);
            state.region = Some(format!(
                "{},{} {}x{}",
                output.x + x.round() as i32,
                output.y + y.round() as i32,
                (w.round() as i32).max(1),
                (h.round() as i32).max(1)
            ));
        }
        // Read the frozen picture: that is what the user pointed at.
        self.read(move || capture::crop(&screenshot, selection.fraction))
            .await;
        Ok(())
    }

    /// Hides the panel so it isn't in the screenshot, giving the compositor a
    /// moment to redraw without it. Returns whether it was visible.
    async fn hide_for_screenshot(&self) -> bool {
        let was_visible = self.window.is_visible();
        self.hide();
        if was_visible {
            glib::timeout_future(Duration::from_millis(180)).await;
        }
        was_visible
    }

    /// Reads the remembered area again (or the whole screen if none, or if
    /// `full_screen` is set).
    pub fn capture(self: &Rc<Self>, full_screen: bool) {
        if full_screen {
            self.state.borrow_mut().region = None;
        }
        let this = self.clone();
        glib::spawn_future_local(async move { this.capture_now().await });
    }

    async fn capture_now(self: &Rc<Self>) {
        self.hide_for_screenshot().await;
        let region = self.state.borrow().region.clone();
        self.read(move || capture::screenshot(region.as_deref()))
            .await;
    }

    /// Runs OCR on the picture `image` produces and shows the words.
    async fn read(
        self: &Rc<Self>,
        image: impl FnOnce() -> Result<Vec<u8>, String> + Send + 'static,
    ) {
        let config = self.config.clone();
        match background(move || capture::ocr(&image()?, &config)).await {
            Ok(tokens) => self.set_lines(text::to_lines(tokens)),
            Err(e) => self.set_status(&e, true),
        }
        self.show();
    }

    fn set_lines(self: &Rc<Self>, lines: Vec<Line>) {
        while let Some(child) = self.words.first_child() {
            self.words.remove(&child);
        }
        let mut buttons = Vec::new();
        for line in &lines {
            for word in &line.words {
                let button = Button::with_label(&word.text);
                button.add_css_class("word");
                if word.unsure {
                    button.add_css_class("unsure");
                    button.set_tooltip_text(Some("Hard to read, so it may be wrong"));
                }
                let weak = Rc::downgrade(self);
                let (w, ctx) = (word.text.clone(), line.text.clone());
                button.connect_clicked(move |_| {
                    if let Some(o) = weak.upgrade() {
                        o.lookup(w.clone(), Some(ctx.clone()));
                    }
                });
                self.words.insert(&button, -1);
                buttons.push((word.text.clone(), button));
            }
        }

        let all_text: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
        self.source.set_text(&all_text.join("\n"));
        self.source.set_visible(!lines.is_empty());
        self.source.remove_css_class("translated");
        self.translate.set_visible(!lines.is_empty());
        self.translate.set_sensitive(true);
        if lines.is_empty() {
            self.set_status(
                "No text found. Try selecting a tighter area (Mod+Alt+S).",
                true,
            );
        } else {
            self.set_status("Click a word to look it up.", false);
        }

        // The previous word's details don't belong to this text.
        self.detail.set_visible(false);
        let mut state = self.state.borrow_mut();
        state.word = None;
        state.entry = None;
        state.lines = lines;
        state.translations.clear();
        state.word_buttons = buttons;
        drop(state);
        self.refresh_known();
    }

    // ---- translation ------------------------------------------------------

    /// Shows typed text as if it had been read from the screen, translated.
    pub fn translate_text(self: &Rc<Self>, text: &str) {
        let tokens = text
            .lines()
            .map(|l| {
                l.split_whitespace()
                    .map(|w| (w.to_owned(), 100.0))
                    .collect()
            })
            .collect();
        self.set_lines(text::to_lines(tokens));
        self.translate();
    }

    /// Translates the text on the panel into English.
    pub fn translate(self: &Rc<Self>) {
        self.show();
        let sentences =
            |state: &State| text::sentences(state.lines.iter().map(|l| l.text.as_str()));
        let finnish = sentences(&self.state.borrow());
        if finnish.is_empty() {
            self.set_status("Nothing to translate yet. Select some text first.", true);
            return;
        }
        self.translate.set_sensitive(false);
        self.set_status("Käännetään…", false);

        let this = self.clone();
        glib::spawn_future_local(async move {
            let result = this.run_translator(finnish.clone()).await;
            // The user may have read other text in the meantime.
            if sentences(&this.state.borrow()) != finnish {
                return;
            }
            match result {
                Ok(english) => this.show_translation(finnish.into_iter().zip(english).collect()),
                Err(e) => {
                    this.translate.set_sensitive(true);
                    this.set_status(&e, true);
                }
            }
        });
    }

    /// Translates each text, showing progress while the model downloads.
    async fn run_translator(self: &Rc<Self>, input: Vec<String>) -> Result<Vec<String>, String> {
        let progress = self.download_progress("the translator (110 MB)");
        background(move || translate::translate(&input, &progress)).await
    }

    /// A callback for worker threads that shows a download's percentage.
    fn download_progress(self: &Rc<Self>, what: &'static str) -> impl Fn(u64) + Send + 'static {
        let (progress, updates) = async_channel::unbounded::<u64>();
        let this = self.clone();
        glib::spawn_future_local(async move {
            while let Ok(percent) = updates.recv().await {
                this.set_status(&format!("Downloading {what}, only once… {percent}%"), false);
            }
        });
        let last = Cell::new(u64::MAX);
        move |percent| {
            if last.replace(percent) != percent {
                let _ = progress.try_send(percent);
            }
        }
    }

    fn show_translation(&self, pairs: Vec<(String, String)>) {
        let markup: Vec<String> = pairs
            .iter()
            .map(|(fi, en)| {
                format!(
                    "<span size=\"small\" style=\"italic\" alpha=\"60%\">{}</span>\n{}",
                    glib::markup_escape_text(fi),
                    glib::markup_escape_text(en)
                )
            })
            .collect();
        self.source.set_markup(&markup.join("\n"));
        self.source.add_css_class("translated");
        self.translate.set_visible(false);
        self.set_status("Machine translation. Click a word to look it up.", false);
        self.state.borrow_mut().translations = pairs;
    }

    // ---- lookup -------------------------------------------------------------

    pub fn lookup(self: &Rc<Self>, word: String, context: Option<String>) {
        {
            let mut state = self.state.borrow_mut();
            for (w, b) in &state.word_buttons {
                if *w == word {
                    b.add_css_class("selected");
                } else {
                    b.remove_css_class("selected");
                }
            }
            state.word = Some(word.clone());
            state.context = context;
            state.entry = None;
        }
        self.show();

        let cached = self.state.borrow().lookups.get(&word).cloned();
        if let Some(entry) = cached {
            self.show_entry(&word, entry);
            return;
        }

        self.set_status(&format!("Haetaan “{word}”…"), false);
        let this = self.clone();
        glib::spawn_future_local(async move {
            let w = word.clone();
            let result = background(move || dict::lookup(&w)).await;
            // Ignore results for a word the user has already moved on from.
            if this.state.borrow().word.as_deref() != Some(word.as_str()) {
                return;
            }
            match result {
                Ok(entry) => {
                    this.state
                        .borrow_mut()
                        .lookups
                        .insert(word.clone(), entry.clone());
                    this.show_entry(&word, entry);
                }
                Err(e) => this.set_status(&e, true),
            }
        });
    }

    fn show_entry(self: &Rc<Self>, word: &str, entry: Option<Entry>) {
        let esc = |s: &str| glib::markup_escape_text(s).to_string();
        self.detail.set_visible(true);
        self.play.set_sensitive(true);

        let Some(e) = entry else {
            self.headword.set_text(word);
            self.forms.set_visible(false);
            self.ipa.set_visible(false);
            self.meaning.set_text(
                "Not in Wiktionary. If the word was misread, correct it in the search box above and press Enter.",
            );
            // Ready to be corrected.
            self.search.set_text(word);
            self.anki.set_sensitive(false);
            self.anki.set_label("＋ Anki");
            self.set_status("No Finnish entry found.", true);
            return;
        };

        if e.lemma.to_lowercase() == word.to_lowercase() {
            self.headword.set_text(&e.lemma);
        } else {
            self.headword.set_markup(&format!(
                "{}  <span size=\"small\" weight=\"normal\" alpha=\"60%\">← {}</span>",
                esc(&e.lemma),
                esc(word)
            ));
        }
        self.forms.set_text(&e.forms.join("\n"));
        self.forms.set_visible(!e.forms.is_empty());
        self.ipa.set_text(e.ipa.as_deref().unwrap_or(""));
        self.ipa.set_visible(e.ipa.is_some());

        let mut markup = String::new();
        for sense in &e.senses {
            if !markup.is_empty() {
                markup.push('\n');
            }
            let pos = esc(&sense.pos.to_lowercase());
            if sense.lemma == e.lemma {
                markup.push_str(&format!("<i>{pos}</i>\n"));
            } else {
                markup.push_str(&format!("<b>{}</b> <i>{pos}</i>\n", esc(&sense.lemma)));
            }
            for (i, d) in sense.definitions.iter().take(6).enumerate() {
                markup.push_str(&format!("  {}. {}\n", i + 1, esc(d)));
            }
            for (ex, tr) in sense.examples.iter().take(2) {
                markup.push_str(&format!("     <span alpha=\"70%\">„{}”</span>", esc(ex)));
                if let Some(tr) = tr {
                    markup.push_str(&format!(" <span alpha=\"50%\">– {}</span>", esc(tr)));
                }
                markup.push('\n');
            }
        }
        if markup.is_empty() {
            markup = "<i>No definitions found.</i>".into();
        }
        self.meaning.set_markup(markup.trim_end());
        self.set_status("", false);
        self.state.borrow_mut().entry = Some(e);
        self.show_known();
        self.refresh_known();
    }

    // ---- audio --------------------------------------------------------------

    /// Pronunciation for the current entry, fetched once and cached.
    async fn current_audio(self: &Rc<Self>) -> Result<Audio, String> {
        let (entry, word) = {
            let s = self.state.borrow();
            (s.entry.clone(), s.word.clone())
        };
        let key = match (&entry, &word) {
            (Some(e), _) => e.lemma.clone(),
            (None, Some(w)) => w.clone(),
            (None, None) => return Err("No word selected".into()),
        };
        if let Some(a) = self.state.borrow().audio.get(&key) {
            return Ok(a.clone());
        }
        let cache_key = key.clone();
        let config = self.config.clone();
        let progress = self.download_progress("the Finnish voice (63 MB)");
        let audio = background(move || match entry {
            Some(e) => audio::pronunciation(&e, &config, &progress),
            None => audio::speak(&key, &config, &progress),
        })
        .await?;
        self.state
            .borrow_mut()
            .audio
            .insert(cache_key, audio.clone());
        Ok(audio)
    }

    fn play(self: &Rc<Self>) {
        let this = self.clone();
        glib::spawn_future_local(async move {
            this.play.set_sensitive(false);
            match this.current_audio().await {
                Ok(audio) => {
                    let note = if audio.recorded {
                        "native recording"
                    } else {
                        "synthetic voice"
                    };
                    this.set_status(&format!("▶ {note}"), false);
                    if let Err(e) = background(move || audio::play(&audio)).await {
                        this.set_status(&e, true);
                    }
                }
                Err(e) => this.set_status(&e, true),
            }
            this.play.set_sensitive(true);
        });
    }

    // ---- Anki ---------------------------------------------------------------

    /// Asks Anki which words already have a card, then marks them. It asks
    /// every time because cards can be added or deleted in Anki itself.
    fn refresh_known(self: &Rc<Self>) {
        let this = self.clone();
        glib::spawn_future_local(async move {
            let config = this.config.clone();
            // Anki may simply not be open; that only matters when adding.
            if let Ok(known) = background(move || anki::known_words(&config)).await {
                this.state.borrow_mut().known = known;
                this.show_known();
            }
        });
    }

    /// Marks known words on the panel and sets the Anki button to match.
    fn show_known(&self) {
        let state = self.state.borrow();
        for (word, button) in &state.word_buttons {
            let lower = word.to_lowercase();
            // Another form of a known word counts once it has been looked up.
            let lemma = state.lookups.get(word).and_then(|e| e.as_ref());
            let known = state.known.words.contains(&lower)
                || state.known.lemmas.contains(&lower)
                || lemma.is_some_and(|e| state.known.lemmas.contains(&e.lemma.to_lowercase()));
            if known {
                button.add_css_class("known");
            } else {
                button.remove_css_class("known");
            }
        }
        // While a card is being added, its own code controls the button.
        if let Some(entry) = &state.entry
            && !self.adding.get()
        {
            let known = state.known.lemmas.contains(&entry.lemma.to_lowercase());
            self.anki.set_sensitive(!known);
            self.anki
                .set_label(if known { "✓ Jo Ankissa" } else { "＋ Anki" });
        }
    }

    fn add_to_anki(self: &Rc<Self>) {
        let Some(entry) = self.state.borrow().entry.clone() else {
            return;
        };
        let (finnish, known) = {
            let state = self.state.borrow();
            let finnish = state.context.as_deref().map(|line| {
                // The whole sentence, which may span several screen lines.
                text::sentences(state.lines.iter().map(|l| l.text.as_str()))
                    .into_iter()
                    .filter(|s| s.contains(line) || line.contains(s.as_str()))
                    .find(|s| s.contains(&entry.word))
                    .unwrap_or_else(|| line.to_owned())
            });
            let known = state
                .translations
                .iter()
                .find(|(fi, _)| Some(fi) == finnish.as_ref())
                .map(|(_, en)| en.clone());
            (finnish, known)
        };
        // Words typed by hand have no sentence; Wiktionary often has one.
        let mut example = match finnish {
            Some(finnish) => Some(anki::Example {
                finnish,
                english: known,
            }),
            None => entry
                .senses
                .iter()
                .flat_map(|s| &s.examples)
                .max_by_key(|(_, english)| english.is_some())
                .map(|(fi, en)| anki::Example {
                    finnish: fi.clone(),
                    english: en.clone(),
                }),
        };
        let this = self.clone();
        glib::spawn_future_local(async move {
            this.adding.set(true);
            this.anki.set_sensitive(false);
            this.set_status("Lisätään Ankiin…", false);
            let audio = this.current_audio().await.ok();

            let mut input = vec![entry.word.clone()];
            if let Some(e) = example.as_ref().filter(|e| e.english.is_none()) {
                input.push(e.finnish.clone());
            }
            // A card without a machine translation is still worth having.
            let mut machine = None;
            let mut problem = None;
            match this.run_translator(input).await {
                Ok(english) => {
                    let mut english = english.into_iter();
                    machine = english.next();
                    if let (Some(e), Some(text)) = (example.as_mut(), english.next()) {
                        e.english = Some(text);
                    }
                }
                Err(e) => problem = Some(e),
            }

            let config = this.config.clone();
            let added = entry.clone();
            let result = background(move || {
                anki::add_card(
                    &config,
                    &added,
                    example.as_ref(),
                    machine.as_deref(),
                    audio.as_ref(),
                )
            })
            .await;
            this.adding.set(false);
            if result.is_ok() {
                let known = &mut this.state.borrow_mut().known;
                known.lemmas.insert(entry.lemma.to_lowercase());
                known.words.insert(entry.word.to_lowercase());
            }
            // Another word may be open by now, so the button follows that one.
            this.show_known();
            let (lemma, deck) = (&entry.lemma, &this.config.anki_deck);
            match (result, problem) {
                (Ok(Added::New), None) => {
                    this.set_status(&format!("Added “{lemma}” to deck “{deck}”."), false)
                }
                (Ok(Added::New), Some(e)) => this.set_status(
                    &format!("Added “{lemma}” to “{deck}”, but not fully translated: {e}"),
                    true,
                ),
                (Ok(Added::AlreadyInDeck), _) => {
                    this.set_status(&format!("“{lemma}” is already in your deck."), false)
                }
                (Err(e), _) => this.set_status(&e, true),
            }
        });
    }

    fn open_wiktionary(&self) {
        let url = {
            let s = self.state.borrow();
            match (&s.entry, &s.word) {
                (Some(e), _) => e.wiktionary_url(),
                (None, Some(w)) => format!(
                    "https://en.wiktionary.org/w/index.php?search={}",
                    glib::Uri::escape_string(w, None, false)
                ),
                (None, None) => return,
            }
        };
        gtk4::UriLauncher::new(&url).launch(Some(&self.window), gio::Cancellable::NONE, |_| {});
    }
}
