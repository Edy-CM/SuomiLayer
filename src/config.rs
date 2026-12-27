//! User settings, read from `~/.config/finnish-overlay/config.toml`.
//! Every field is optional; missing ones use the defaults below.

use serde::Deserialize;
use std::path::PathBuf;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Tesseract language(s), e.g. "fin" or "fin+eng".
    pub ocr_lang: String,
    /// Tesseract page segmentation mode. 6 = one block of text (good for a
    /// selected chat/dialog box), 11 = scattered text (good for full screens).
    pub ocr_psm: u8,
    /// Enlargement before OCR, applied after pixel fonts are shrunk to their
    /// native size.
    pub ocr_scale: u32,
    /// Anki deck that new cards go into.
    pub anki_deck: String,
    /// Anki note type created and used by the app.
    pub anki_model: String,
    /// AnkiConnect address.
    pub anki_url: String,
    /// espeak-ng voice used when Wiktionary has no recording.
    pub tts_voice: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            ocr_lang: "fin".into(),
            ocr_psm: 6,
            ocr_scale: 3,
            anki_deck: "Suomi".into(),
            anki_model: "Suomi Overlay".into(),
            anki_url: "http://127.0.0.1:8765".into(),
            tts_voice: "fi".into(),
        }
    }
}

impl Config {
    pub fn path() -> Option<PathBuf> {
        dirs::config_dir().map(|d| d.join("finnish-overlay").join("config.toml"))
    }

    pub fn load() -> Self {
        let Some(path) = Self::path() else {
            return Self::default();
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).unwrap_or_else(|e| {
                eprintln!("finnish-overlay: ignoring invalid {}: {e}", path.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        }
    }
}

/// Folder for downloaded audio and other cached files.
pub fn cache_dir() -> PathBuf {
    let dir = dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("finnish-overlay");
    let _ = std::fs::create_dir_all(&dir);
    dir
}
