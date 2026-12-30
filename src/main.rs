//! finnish-overlay: read Finnish text from any app or game, look words up,
//! hear them, and add them to Anki.
//!
//! The first run starts the overlay in the background; later runs (e.g.
//! from a niri key binding) send it a command and exit.

mod anki;
mod audio;
mod capture;
mod config;
mod dict;
mod english;
mod forms;
mod marian;
mod models;
mod selector;
mod text;
mod translate;
mod ui;
mod voice;

use gtk4::prelude::*;
use gtk4::{Application, gio, glib};
use std::cell::OnceCell;
use std::rc::Rc;

const APP_ID: &str = "io.github.finnish_overlay";

const HELP: &str = "\
finnish-overlay: learn Finnish from the text on your screen

USAGE:
    finnish-overlay [COMMAND]

COMMANDS:
    show            Show the panel (default; starts the overlay if needed)
    select          Drag over a screen area, then read the text in it
    capture         Read the last selected area again (whole screen if none)
    screen          Read the whole focused screen
    lookup WORD     Look up a word
    english [TEXT]  Put an English word or sentence into Finnish
    translate [TEXT]
                    Translate TEXT, or the text read last, into English
    toggle          Show or hide the panel
    hide            Hide the panel
    quit            Stop the overlay

Bind `select` and `capture` to keys in your compositor, e.g. for niri:
    Mod+Alt+S { spawn \"finnish-overlay\" \"select\"; }
    Mod+Alt+F { spawn \"finnish-overlay\" \"capture\"; }
    Mod+Alt+E { spawn \"finnish-overlay\" \"english\"; }
";

const COMMANDS: [&str; 10] = [
    "show",
    "select",
    "capture",
    "screen",
    "lookup",
    "english",
    "translate",
    "toggle",
    "hide",
    "quit",
];

fn main() -> glib::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("-h" | "--help" | "help") => {
            print!("{HELP}");
            return glib::ExitCode::SUCCESS;
        }
        Some("lookup") if args.len() < 3 => {
            eprintln!("usage: finnish-overlay lookup WORD");
            return glib::ExitCode::FAILURE;
        }
        Some(cmd) if !COMMANDS.contains(&cmd) => {
            eprintln!("unknown command '{cmd}'\n\n{HELP}");
            return glib::ExitCode::FAILURE;
        }
        _ => {}
    }

    let app = Application::builder()
        .application_id(APP_ID)
        .flags(gio::ApplicationFlags::HANDLES_COMMAND_LINE)
        .build();

    let overlay: Rc<OnceCell<Rc<ui::Overlay>>> = Rc::default();

    let cell = overlay.clone();
    app.connect_startup(move |app| {
        // Keep running while the panel is hidden.
        std::mem::forget(app.hold());
        ui::load_css();
        let _ = cell.set(ui::Overlay::new(app));
    });

    // Runs in the overlay's process, for its own start and for every later
    // `finnish-overlay <command>`.
    app.connect_command_line(move |app, cmdline| {
        let args: Vec<String> = cmdline
            .arguments()
            .iter()
            .skip(1)
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let Some(o) = overlay.get() else {
            return glib::ExitCode::FAILURE;
        };
        match args.first().map(String::as_str) {
            None | Some("show") => o.show(),
            Some("select") => o.select(),
            Some("capture") => o.capture(false),
            Some("screen") => o.capture(true),
            Some("lookup") => o.lookup(args[1..].join(" "), None),
            Some("english") => o.english(&args[1..].join(" ")),
            Some("translate") if args.len() > 1 => o.translate_text(&args[1..].join(" ")),
            Some("translate") => o.translate(),
            Some("toggle") => o.toggle(),
            Some("hide") => o.hide(),
            Some("quit") => app.quit(),
            Some(_) => return glib::ExitCode::FAILURE,
        }
        glib::ExitCode::SUCCESS
    });

    app.run_with_args(&args)
}
