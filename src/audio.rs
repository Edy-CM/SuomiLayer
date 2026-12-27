//! Pronunciation audio: Wiktionary recordings when they exist, otherwise the
//! neural voice, with espeak-ng's robotic one as a last resort.
//!
//! Everything here blocks, so call it from a worker thread.

use crate::config::{Config, cache_dir};
use crate::dict::{self, Entry};
use crate::voice;
use std::process::{Command, Stdio};

pub type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone)]
pub struct Audio {
    pub bytes: Vec<u8>,
    /// File extension, e.g. "ogg" or "wav".
    pub ext: String,
    /// true for a native speaker's recording, false for synthetic speech.
    pub recorded: bool,
}

/// Speaks `text`. `progress` gets the percentage while the neural voice is
/// being downloaded.
pub fn speak(text: &str, config: &Config, progress: &dyn Fn(u64)) -> Result<Audio> {
    if config.neural_voice {
        match voice::speak(text, progress) {
            Ok(bytes) => {
                return Ok(Audio {
                    bytes,
                    ext: "wav".into(),
                    recorded: false,
                });
            }
            Err(e) => eprintln!("finnish-overlay: neural voice unavailable ({e}), using espeak-ng"),
        }
    }
    speak_espeak(text, config)
}

fn speak_espeak(text: &str, config: &Config) -> Result<Audio> {
    let out = Command::new("espeak-ng")
        .args(["-v", &config.tts_voice, "-s", "135", "--stdout", text])
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => "`espeak-ng` is not installed".to_string(),
            _ => format!("espeak-ng: {e}"),
        })?;
    if !out.status.success() || out.stdout.is_empty() {
        return Err(format!(
            "espeak-ng failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(Audio {
        bytes: out.stdout,
        ext: "wav".into(),
        recorded: false,
    })
}

/// Pronunciation of the entry's base form.
pub fn pronunciation(entry: &Entry, config: &Config, progress: &dyn Fn(u64)) -> Result<Audio> {
    if let Some(url) = dict::recording_url(&entry.lemma) {
        match dict::download(&url) {
            Ok(bytes) => {
                let ext = url.rsplit('.').next().unwrap_or("ogg").to_lowercase();
                return Ok(Audio {
                    bytes,
                    ext,
                    recorded: true,
                });
            }
            Err(e) => eprintln!("finnish-overlay: recording unavailable ({e}), using speech"),
        }
    }
    speak(&entry.lemma, config, progress)
}

/// Plays audio and waits until it finishes.
pub fn play(audio: &Audio) -> Result<()> {
    let path = cache_dir().join(format!("playing.{}", audio.ext));
    std::fs::write(&path, &audio.bytes).map_err(|e| format!("could not write audio: {e}"))?;
    let path = path.to_string_lossy().into_owned();

    let players: [(&str, &[&str]); 3] = [
        ("pw-play", &[]),
        ("paplay", &[]),
        ("ffplay", &["-nodisp", "-autoexit", "-loglevel", "quiet"]),
    ];
    for (player, args) in players {
        match Command::new(player)
            .args(args)
            .arg(&path)
            .stderr(Stdio::null())
            .status()
        {
            Ok(status) if status.success() => return Ok(()),
            _ => continue, // missing player or unsupported format: try the next one
        }
    }
    Err("could not play audio (tried pw-play, paplay, ffplay)".into())
}
