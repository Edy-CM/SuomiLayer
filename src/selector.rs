//! Full-screen area picker: shows a frozen screenshot, dimmed, and lets the
//! user drag a box over the text. Because the picture is frozen, text that
//! would fade away (game chat, subtitles) stays put while selecting.

use gtk4::prelude::*;
use gtk4::{
    Application, ApplicationWindow, DrawingArea, EventControllerKey, EventControllerMotion,
    GestureClick, GestureDrag, Label, Overlay, Picture, cairo, gdk, glib,
};
use std::cell::Cell;
use std::f64::consts::{FRAC_PI_2, PI};
use std::rc::Rc;

/// x, y, width, height.
pub type Rect = (f64, f64, f64, f64);

/// Smaller boxes are treated as accidental clicks.
const MIN_SIZE: f64 = 8.0;

#[derive(Debug, Clone, Copy)]
pub struct Selection {
    /// The box in the monitor's logical pixels.
    pub logical: Rect,
    /// The same box as fractions (0–1) of the monitor.
    pub fraction: Rect,
}

#[derive(Default)]
struct Picking {
    start: Cell<Option<(f64, f64)>>,
    pointer: Cell<Option<(f64, f64)>>,
}

impl Picking {
    fn rect(&self) -> Option<Rect> {
        let ((ax, ay), (bx, by)) = (self.start.get()?, self.pointer.get()?);
        Some((ax.min(bx), ay.min(by), (ax - bx).abs(), (ay - by).abs()))
    }
}

/// Shows the picker over `screenshot`. `previous` is the last area, offered
/// for reuse. Returns `None` if the user cancels.
pub async fn pick(
    app: &Application,
    screenshot: &[u8],
    monitor: Option<&gdk::Monitor>,
    previous: Option<Rect>,
) -> Result<Option<Selection>, String> {
    let texture = gdk::Texture::from_bytes(&glib::Bytes::from(screenshot))
        .map_err(|e| format!("bad screenshot: {e}"))?;

    let window = ApplicationWindow::builder()
        .application(app)
        .title("Select text")
        .build();
    window.add_css_class("selector");
    cover_monitor(&window, monitor);

    let picture = Picture::for_paintable(&texture);
    picture.set_content_fit(gtk4::ContentFit::Fill);
    picture.set_can_shrink(true);
    let shade = DrawingArea::new();
    shade.set_cursor_from_name(Some("crosshair"));
    let hint = Label::new(Some(if previous.is_some() {
        "Drag over the Finnish text   ·   Enter: same area as before   ·   Esc: cancel"
    } else {
        "Drag over the Finnish text   ·   Esc: cancel"
    }));
    hint.add_css_class("hint");
    hint.set_halign(gtk4::Align::Center);
    hint.set_valign(gtk4::Align::Start);
    hint.set_margin_top(36);
    hint.set_can_target(false);
    let layers = Overlay::new();
    layers.set_child(Some(&picture));
    layers.add_overlay(&shade);
    layers.add_overlay(&hint);
    window.set_child(Some(&layers));

    let picking = Rc::new(Picking::default());
    let p = picking.clone();
    shade.set_draw_func(move |_, cr, w, h| {
        // Drawing only fails if the surface is gone, and then it's moot.
        let _ = draw(cr, (w as f64, h as f64), &p, previous);
    });

    // The first answer wins; closing the window any other way cancels.
    let (tx, rx) = async_channel::bounded::<Option<Rect>>(1);
    let answer = Rc::new(move |rect: Option<Rect>| {
        let _ = tx.try_send(rect);
    });

    let motion = EventControllerMotion::new();
    let (p, area) = (picking.clone(), shade.clone());
    motion.connect_motion(move |_, x, y| {
        p.pointer.set(Some((x, y)));
        area.queue_draw();
    });
    shade.add_controller(motion);

    let drag = GestureDrag::new();
    let (p, h) = (picking.clone(), hint.clone());
    drag.connect_drag_begin(move |_, x, y| {
        p.start.set(Some((x, y)));
        p.pointer.set(Some((x, y)));
        h.set_visible(false);
    });
    let (p, area) = (picking.clone(), shade.clone());
    drag.connect_drag_update(move |g, dx, dy| {
        if let Some((x, y)) = g.start_point() {
            let (w, h) = (area.width() as f64, area.height() as f64);
            p.pointer
                .set(Some(((x + dx).clamp(0.0, w), (y + dy).clamp(0.0, h))));
            area.queue_draw();
        }
    });
    let (p, area, h, done) = (picking, shade.clone(), hint, answer.clone());
    drag.connect_drag_end(move |_, _, _| match p.rect() {
        Some(r) if r.2 >= MIN_SIZE && r.3 >= MIN_SIZE => done(Some(r)),
        _ => {
            p.start.set(None);
            h.set_visible(true);
            area.queue_draw();
        }
    });
    shade.add_controller(drag);

    let right_click = GestureClick::builder()
        .button(gdk::BUTTON_SECONDARY)
        .build();
    let done = answer.clone();
    right_click.connect_pressed(move |_, _, _, _| done(None));
    shade.add_controller(right_click);

    let keys = EventControllerKey::new();
    let done = answer.clone();
    keys.connect_key_pressed(move |_, key, _, _| {
        match key {
            gdk::Key::Escape => done(None),
            gdk::Key::Return | gdk::Key::KP_Enter if previous.is_some() => done(previous),
            _ => return glib::Propagation::Proceed,
        }
        glib::Propagation::Stop
    });
    window.add_controller(keys);
    window.connect_close_request(move |_| {
        answer(None);
        glib::Propagation::Proceed
    });

    window.present();
    let rect = rx.recv().await.ok().flatten();
    let (w, h) = (shade.width().max(1) as f64, shade.height().max(1) as f64);
    window.destroy();

    Ok(rect.map(|r| Selection {
        logical: r,
        fraction: (r.0 / w, r.1 / h, r.2 / w, r.3 / h),
    }))
}

#[cfg(feature = "layer-shell")]
fn cover_monitor(window: &ApplicationWindow, monitor: Option<&gdk::Monitor>) {
    use gtk4_layer_shell::{Edge, KeyboardMode, Layer, LayerShell};
    window.init_layer_shell();
    window.set_namespace(Some("finnish-overlay-selector"));
    window.set_layer(Layer::Overlay);
    window.set_monitor(monitor);
    window.set_exclusive_zone(-1);
    // Esc and Enter must reach the picker, not the game.
    window.set_keyboard_mode(KeyboardMode::Exclusive);
    for edge in [Edge::Top, Edge::Right, Edge::Bottom, Edge::Left] {
        window.set_anchor(edge, true);
    }
}

#[cfg(not(feature = "layer-shell"))]
fn cover_monitor(window: &ApplicationWindow, monitor: Option<&gdk::Monitor>) {
    match monitor {
        Some(m) => window.fullscreen_on_monitor(m),
        None => window.fullscreen(),
    }
}

fn rounded(cr: &cairo::Context, (x, y, w, h): Rect, radius: f64) {
    let r = radius.min(w / 2.0).min(h / 2.0);
    cr.new_sub_path();
    cr.arc(x + w - r, y + r, r, -FRAC_PI_2, 0.0);
    cr.arc(x + w - r, y + h - r, r, 0.0, FRAC_PI_2);
    cr.arc(x + r, y + h - r, r, FRAC_PI_2, PI);
    cr.arc(x + r, y + r, r, PI, PI + FRAC_PI_2);
    cr.close_path();
}

fn draw(
    cr: &cairo::Context,
    (w, h): (f64, f64),
    picking: &Picking,
    previous: Option<Rect>,
) -> Result<(), cairo::Error> {
    // Dim everything except the box.
    cr.set_fill_rule(cairo::FillRule::EvenOdd);
    cr.rectangle(0.0, 0.0, w, h);
    let selected = picking.rect();
    if let Some(r) = selected {
        rounded(cr, r, 6.0);
    }
    cr.set_source_rgba(0.04, 0.05, 0.09, 0.5);
    cr.fill()?;

    if let Some(r) = selected {
        rounded(cr, r, 6.0);
        cr.set_source_rgb(0.56, 0.71, 1.0);
        cr.set_line_width(2.0);
        return cr.stroke();
    }

    if let Some(r) = previous {
        rounded(cr, r, 6.0);
        cr.set_source_rgba(0.56, 0.71, 1.0, 0.75);
        cr.set_line_width(1.5);
        cr.set_dash(&[7.0, 5.0], 0.0);
        cr.stroke()?;
        cr.set_dash(&[], 0.0);
    }
    // Guide lines help line the box up with the text.
    if let Some((x, y)) = picking.pointer.get() {
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.3);
        cr.set_line_width(1.0);
        cr.move_to(x.floor() + 0.5, 0.0);
        cr.line_to(x.floor() + 0.5, h);
        cr.move_to(0.0, y.floor() + 0.5);
        cr.line_to(w, y.floor() + 0.5);
        cr.stroke()?;
    }
    Ok(())
}
