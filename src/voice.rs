//! Offline neural Finnish voice: the Piper voice "Harri", trained on public
//! domain recordings (CC0). espeak-ng turns spelling into phonemes and the
//! model turns those into sound. Downloaded the first time it is needed.
//!
//! Everything here blocks, so call it from a worker thread.

use crate::models::{self, ModelFile};
use rten::Model;
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, Tensor};
use std::collections::HashMap;
use std::process::Command;
use std::sync::{Arc, Mutex};

pub type Result<T> = std::result::Result<T, String>;

/// Pinned, so an update of the repository can't change the files unnoticed.
const SOURCE: &str = "https://huggingface.co/rhasspy/piper-voices/resolve/6992629d6fdfcf57cbf19cae34e747a532a390f6/fi/fi_FI/harri/medium";

const FILES: [ModelFile; 2] = [
    (
        "fi_FI-harri-medium.onnx.json",
        "voice.json",
        6_079,
        "716ad6fd8cadcdf2f926e76d6f5ce757a93a3fe55e78077319006ea27e60777f",
    ),
    (
        "fi_FI-harri-medium.onnx",
        "voice.onnx",
        63_221_984,
        "315cd970fc5e3dbae98998cbe9926527196c0a3ebdc7e02e21bd9e7325fd085b",
    ),
];

const SAMPLE_RATE: usize = 22_050;
/// Loudness is measured in 10 ms steps.
const STEP: usize = SAMPLE_RATE / 100;

/// The model learned from whole sentences and mumbles single words, so a
/// word is spoken at the end of this sentence and then cut out.
const LEAD_IN: &str = "Suomenkielinen sana on";

struct Voice {
    model: Model,
    phoneme_ids: HashMap<String, i32>,
}

/// The loaded voice, kept in memory after the first use.
fn voice(progress: &dyn Fn(u64)) -> Result<Arc<Voice>> {
    static LOADED: Mutex<Option<Arc<Voice>>> = Mutex::new(None);
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(voice) = &*loaded {
        return Ok(voice.clone());
    }
    let dir = models::fetch("voice-fi-harri", SOURCE, &FILES, progress)?;
    let config = std::fs::read(dir.join("voice.json")).map_err(|e| e.to_string())?;
    let config: serde_json::Value = serde_json::from_slice(&config).map_err(|e| e.to_string())?;
    let phoneme_ids = config["phoneme_id_map"]
        .as_object()
        .ok_or("the voice has no phoneme list")?
        .iter()
        .filter_map(|(phoneme, ids)| Some((phoneme.clone(), ids[0].as_i64()? as i32)))
        .collect();
    let model = Model::load_file(dir.join("voice.onnx")).map_err(|e| e.to_string())?;
    let voice = Arc::new(Voice { model, phoneme_ids });
    *loaded = Some(voice.clone());
    Ok(voice)
}

/// Speaks a word or phrase and returns WAV bytes.
pub fn speak(text: &str, progress: &dyn Fn(u64)) -> Result<Vec<u8>> {
    let voice = voice(progress)?;
    let phonemes = phonemes(text)?;
    if phonemes.is_empty() {
        return Err(format!("don't know how to pronounce “{text}”"));
    }
    // Phrases are long enough to come out clearly without help.
    if text.split_whitespace().count() <= 2 {
        let lead_in = self::phonemes(LEAD_IN)?;
        let expected = voice.synthesize(&format!("{lead_in}:"))?;
        let sentence = voice.synthesize(&format!("{lead_in}: {phonemes}."))?;
        if let Some(word) = cut_after(&sentence, speech_end(&loudness(&expected))) {
            return Ok(wav(word));
        }
    }
    Ok(wav(&voice.synthesize(&format!("{phonemes}."))?))
}

/// Phonemes in espeak-ng's notation, which the voice was trained on.
fn phonemes(text: &str) -> Result<String> {
    let out = Command::new("espeak-ng")
        .args(["-v", "fi", "--ipa=1", "-q", "--", text])
        .output()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => "`espeak-ng` is not installed".to_string(),
            _ => format!("espeak-ng: {e}"),
        })?;
    // Phonemes are separated by "_". The glide in "radio" (ra-di-jo) is left
    // empty, which shows as "__".
    let ipa = String::from_utf8_lossy(&out.stdout)
        .replace("__", "ʲ")
        .replace('_', "");
    Ok(ipa.split_whitespace().collect::<Vec<_>>().join(" "))
}

impl Voice {
    fn synthesize(&self, phonemes: &str) -> Result<Vec<f32>> {
        // Start marker, each phoneme followed by padding, end marker.
        let mut ids = vec![1, 0];
        for c in phonemes.chars() {
            if let Some(id) = self.phoneme_ids.get(c.to_string().as_str()) {
                ids.extend([*id, 0]);
            }
        }
        ids.push(2);

        let length = NdTensor::from_data([1], vec![ids.len() as i32]);
        let ids = NdTensor::from_data([1, ids.len()], ids);
        // Variation, slowness, rhythm variation. A little slow and with an
        // even rhythm is best for learners.
        let scales = NdTensor::from_data([3], vec![0.3f32, 1.1, 0.0]);
        let node = |name| self.model.node_id(name).map_err(|e| e.to_string());
        let [sound] = self
            .model
            .run_n(
                vec![
                    (node("input")?, ids.view().into()),
                    (node("input_lengths")?, length.view().into()),
                    (node("scales")?, scales.view().into()),
                ],
                [node("output")?],
                None,
            )
            .map_err(|e| e.to_string())?;
        let sound: Tensor<f32> = sound.try_into().map_err(|_| "unexpected voice output")?;
        Ok(sound.iter().copied().collect())
    }
}

fn loudness(sound: &[f32]) -> Vec<f32> {
    sound
        .chunks(STEP)
        .map(|c| (c.iter().map(|s| s * s).sum::<f32>() / c.len() as f32).sqrt())
        .collect()
}

fn silence_level(loudness: &[f32]) -> f32 {
    loudness.iter().copied().fold(0.0, f32::max) * 0.04
}

/// The step where the last sound ends.
fn speech_end(loudness: &[f32]) -> usize {
    let quiet = silence_level(loudness);
    loudness
        .iter()
        .rposition(|l| *l > quiet)
        .map_or(0, |i| i + 1)
}

/// What is said after the pause nearest to step `expected`. Knowing where to
/// look matters: double consonants, as in "keppi", contain a pause as well.
fn cut_after(sound: &[f32], expected: usize) -> Option<&[f32]> {
    let loudness = loudness(sound);
    let quiet = silence_level(&loudness);
    let end = speech_end(&loudness);
    let mut pauses = Vec::new();
    let mut start = None;
    for (i, l) in loudness[..end].iter().enumerate() {
        match (start, *l <= quiet) {
            (None, true) => start = Some(i),
            (Some(s), false) => {
                if i - s >= 8 {
                    pauses.push((s, i));
                }
                start = None;
            }
            _ => {}
        }
    }
    let (_, word) = *pauses.iter().min_by_key(|(s, _)| s.abs_diff(expected))?;
    // Keep a little of the silence, where soft sounds like "h" begin.
    let from = word.saturating_sub(4) * STEP;
    let to = ((end + 8) * STEP).min(sound.len());
    Some(&sound[from..to])
}

/// 16-bit mono WAV at an even loudness, with short silences around it so
/// players don't swallow the first sound.
fn wav(sound: &[f32]) -> Vec<u8> {
    let peak = sound.iter().fold(0.001f32, |max, s| max.max(s.abs()));
    let silence = vec![0i16; SAMPLE_RATE / 10];
    let samples: Vec<i16> = silence
        .iter()
        .copied()
        .chain(
            sound
                .iter()
                .map(|s| (s / peak * 0.8 * i16::MAX as f32) as i16),
        )
        .chain(silence.iter().copied())
        .collect();

    let size = samples.len() as u32 * 2;
    let rate = SAMPLE_RATE as u32;
    let mut out = Vec::with_capacity(44 + size as usize);
    out.extend(b"RIFF");
    out.extend((36 + size).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes()); // PCM
    out.extend(1u16.to_le_bytes()); // mono
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(size.to_le_bytes());
    out.extend(samples.iter().flat_map(|s| s.to_le_bytes()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_at_the_expected_pause() {
        // Speech, pause, "kep", shorter pause, "pi", trailing silence.
        let part = |steps: usize, level: f32| vec![level; steps * STEP];
        let sound = [
            part(50, 0.5),
            part(12, 0.0),
            part(20, 0.5),
            part(15, 0.0),
            part(20, 0.5),
            part(30, 0.0),
        ]
        .concat();
        let word = cut_after(&sound, 48).unwrap();
        assert_eq!(word.len() / STEP, 4 + 20 + 15 + 20 + 8);
        assert!(cut_after(&part(50, 0.5), 48).is_none());
    }

    /// Writes one WAV per word (downloads the voice):
    /// `WORDS="talo keppi" OUT=/some/folder cargo test speaks -- --ignored`
    #[test]
    #[ignore]
    fn speaks_words() {
        let out = std::path::PathBuf::from(std::env::var("OUT").expect("set OUT"));
        for word in std::env::var("WORDS")
            .expect("set WORDS")
            .split_whitespace()
        {
            std::fs::write(
                out.join(format!("{word}.wav")),
                speak(word, &|_| ()).unwrap(),
            )
            .unwrap();
        }
    }
}
