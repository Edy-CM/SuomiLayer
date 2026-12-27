//! Offline Finnish → English translation of whole sentences, using the
//! OPUS-MT model by Helsinki-NLP (Apache-2.0). The model is downloaded once,
//! the first time a translation is asked for; after that nothing leaves the
//! computer.
//!
//! Everything here blocks, so call it from a worker thread.

use rten::{Model, NodeId};
use rten_tensor::NdTensor;
use rten_tensor::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub type Result<T> = std::result::Result<T, String>;

const END: i32 = 0;
const UNKNOWN: i32 = 1;
const BEAMS: usize = 4;
const WORD_START: char = '▁';

/// Pinned, so an update of the repository can't change the files unnoticed.
const SOURCE: &str =
    "https://huggingface.co/Xenova/opus-mt-fi-en/resolve/a623e4812687be788e3ab720c8a950ab64704793";

/// (path in the repository, local name, size, SHA-256)
const FILES: [(&str, &str, u64, &str); 3] = [
    (
        "tokenizer.json",
        "tokenizer.json",
        5_772_430,
        "bcd82fcb3b9137047f6391e38a787e14935e9c24f99858845275acbac8443f76",
    ),
    (
        "onnx/encoder_model_quantized.onnx",
        "encoder_model_quantized.onnx",
        50_164_638,
        "3891d400cfe8693a6f590078302dabc15cbc7289e194a9261d90eceee573dc82",
    ),
    (
        "onnx/decoder_model_quantized.onnx",
        "decoder_model_quantized.onnx",
        57_085_630,
        "d1001aff511a27a09f7f4d1406f7996c1b255fe9c5a40cc0deeb220bd675b615",
    ),
];

fn model_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(crate::config::cache_dir)
        .join("finnish-overlay")
        .join("opus-mt-fi-en")
}

/// Downloads the model files that are missing, reporting percent done.
fn download_model(dir: &Path, progress: &dyn Fn(u64)) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .build()
        .into();
    let total: u64 = FILES.iter().map(|f| f.2).sum();
    let mut done = 0;
    for (remote, name, size, hash) in FILES {
        let target = dir.join(name);
        if target.exists() {
            done += size;
            continue;
        }
        let fail = |e: &dyn std::fmt::Display| format!("Downloading the translator failed: {e}");
        let mut response = agent
            .get(format!("{SOURCE}/{remote}"))
            .call()
            .map_err(|e| fail(&e))?;
        let mut reader = response.body_mut().with_config().limit(size + 1).reader();
        // Only a complete, verified file gets its final name.
        let partial = dir.join(format!("{name}.part"));
        let mut file = std::fs::File::create(&partial).map_err(|e| fail(&e))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0; 256 * 1024];
        loop {
            let n = reader.read(&mut buffer).map_err(|e| fail(&e))?;
            if n == 0 {
                break;
            }
            hasher.update(&buffer[..n]);
            file.write_all(&buffer[..n]).map_err(|e| fail(&e))?;
            done += n as u64;
            progress(done * 100 / total);
        }
        let actual: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if actual != hash {
            let _ = std::fs::remove_file(&partial);
            return Err(fail(&"the file arrived damaged, please try again"));
        }
        std::fs::rename(&partial, &target).map_err(|e| fail(&e))?;
    }
    Ok(())
}

/// The loaded model, kept in memory after the first use.
fn translator(progress: &dyn Fn(u64)) -> Result<Arc<Translator>> {
    static LOADED: Mutex<Option<Arc<Translator>>> = Mutex::new(None);
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(translator) = &*loaded {
        return Ok(translator.clone());
    }
    let dir = model_dir();
    download_model(&dir, progress)?;
    let translator = Arc::new(Translator::load(&dir)?);
    *loaded = Some(translator.clone());
    Ok(translator)
}

/// Translates each sentence. `progress` gets the percentage while the model
/// is being downloaded.
pub fn translate(sentences: &[String], progress: &dyn Fn(u64)) -> Result<Vec<String>> {
    let translator = translator(progress)?;
    sentences.iter().map(|s| translator.sentence(s)).collect()
}

/// SentencePiece "unigram" tokenizer, read from Hugging Face's
/// `tokenizer.json`: splits a word into the most probable pieces.
struct Tokenizer {
    pieces: Vec<String>,
    scores: HashMap<String, (i32, f32)>,
    longest: usize,
    unknown_score: f32,
}

impl Tokenizer {
    fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let json: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let vocab = json["model"]["vocab"]
            .as_array()
            .ok_or("tokenizer has no vocabulary")?;
        let mut pieces = Vec::with_capacity(vocab.len());
        let mut scores = HashMap::with_capacity(vocab.len());
        let (mut longest, mut lowest) = (1, 0f32);
        for (id, item) in vocab.iter().enumerate() {
            let piece = item[0].as_str().ok_or("bad vocabulary entry")?.to_owned();
            let score = item[1].as_f64().ok_or("bad vocabulary entry")? as f32;
            longest = longest.max(piece.chars().count());
            lowest = lowest.min(score);
            scores.insert(piece.clone(), (id as i32, score));
            pieces.push(piece);
        }
        Ok(Self {
            pieces,
            scores,
            longest,
            unknown_score: lowest - 10.0,
        })
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        let mut ids = Vec::new();
        for word in text.split_whitespace() {
            let chars: Vec<char> = std::iter::once(WORD_START).chain(word.chars()).collect();
            // best[i]: score, start and id of the best last piece ending at i.
            let mut best = vec![(f32::NEG_INFINITY, 0, UNKNOWN); chars.len() + 1];
            best[0].0 = 0.0;
            for end in 1..=chars.len() {
                for start in end.saturating_sub(self.longest)..end {
                    let piece: String = chars[start..end].iter().collect();
                    let (id, score) = match self.scores.get(&piece) {
                        Some(found) => *found,
                        None if end - start == 1 => (UNKNOWN, self.unknown_score),
                        None => continue,
                    };
                    let total = best[start].0 + score;
                    if total > best[end].0 {
                        best[end] = (total, start, id);
                    }
                }
            }
            let first = ids.len();
            let mut end = chars.len();
            while end > 0 {
                ids.push(best[end].2);
                end = best[end].1;
            }
            ids[first..].reverse();
        }
        ids.push(END);
        ids
    }

    fn decode(&self, ids: &[i32]) -> String {
        let text: String = ids
            .iter()
            .filter(|&&id| id > UNKNOWN)
            .filter_map(|&id| self.pieces.get(id as usize))
            .map(String::as_str)
            .collect();
        text.replace(WORD_START, " ").trim().to_owned()
    }
}

/// A partial translation during beam search.
#[derive(Clone)]
struct Beam {
    ids: Vec<i32>,
    score: f32,
}

struct Translator {
    tokenizer: Tokenizer,
    encoder: Model,
    decoder: Model,
}

fn node(model: &Model, name: &str) -> Result<NodeId> {
    model.node_id(name).map_err(|e| e.to_string())
}

impl Translator {
    fn load(dir: &Path) -> Result<Self> {
        let model =
            |name: &str| Model::load_file(dir.join(name)).map_err(|e| format!("{name}: {e}"));
        Ok(Self {
            tokenizer: Tokenizer::load(&dir.join("tokenizer.json"))?,
            encoder: model("encoder_model_quantized.onnx")?,
            decoder: model("decoder_model_quantized.onnx")?,
        })
    }

    /// Translates one sentence.
    fn sentence(&self, text: &str) -> Result<String> {
        let mut source = self.tokenizer.encode(text);
        if source.len() > 200 {
            source.truncate(199);
            source.push(END);
        }
        let length = source.len();
        let input = NdTensor::from_data([1, length], source);
        let mask = NdTensor::from_data([1, length], vec![1i32; length]);
        let [hidden] = self
            .encoder
            .run_n(
                vec![
                    (node(&self.encoder, "input_ids")?, input.view().into()),
                    (node(&self.encoder, "attention_mask")?, mask.view().into()),
                ],
                [node(&self.encoder, "last_hidden_state")?],
                None,
            )
            .map_err(|e| e.to_string())?;
        let hidden: NdTensor<f32, 3> =
            hidden.try_into().map_err(|_| "unexpected encoder output")?;

        // The model starts from the padding token, the last in the vocabulary.
        let start = self.tokenizer.pieces.len() as i32 - 1;
        let mut beams = vec![Beam {
            ids: vec![start],
            score: 0.0,
        }];
        let mut finished: Vec<Beam> = Vec::new();
        let normalized = |b: &Beam| b.score / b.ids.len() as f32;

        for _ in 0..(length * 2 + 10) {
            let count = beams.len();
            let step = beams[0].ids.len();
            let ids: Vec<i32> = beams.iter().flat_map(|b| b.ids.iter().copied()).collect();
            let ids = NdTensor::from_data([count, step], ids);
            let width = hidden.size(2);
            let states = hidden.view().broadcast([count, length, width]).to_tensor();
            let mask = NdTensor::from_data([count, length], vec![1i32; count * length]);
            let [logits] = self
                .decoder
                .run_n(
                    vec![
                        (node(&self.decoder, "input_ids")?, ids.view().into()),
                        (
                            node(&self.decoder, "encoder_attention_mask")?,
                            mask.view().into(),
                        ),
                        (
                            node(&self.decoder, "encoder_hidden_states")?,
                            states.view().into(),
                        ),
                    ],
                    [node(&self.decoder, "logits")?],
                    None,
                )
                .map_err(|e| e.to_string())?;
            let logits: NdTensor<f32, 3> =
                logits.try_into().map_err(|_| "unexpected decoder output")?;

            let mut next: Vec<Beam> = Vec::new();
            for (b, beam) in beams.iter().enumerate() {
                let row: Vec<f32> = logits.slice((b, step - 1)).iter().copied().collect();
                for (id, log_prob) in best_tokens(&row, start) {
                    let mut ids = beam.ids.clone();
                    ids.push(id);
                    next.push(Beam {
                        ids,
                        score: beam.score + log_prob,
                    });
                }
            }
            next.sort_by(|a, b| b.score.total_cmp(&a.score));
            beams.clear();
            for beam in next.into_iter().take(BEAMS) {
                if beam.ids.last() == Some(&END) {
                    finished.push(beam)
                } else {
                    beams.push(beam)
                }
            }
            if beams.is_empty() || finished.len() >= BEAMS {
                break;
            }
        }
        if finished.is_empty() {
            finished = beams;
        }
        finished
            .iter()
            .max_by(|a, b| normalized(a).total_cmp(&normalized(b)))
            .map(|b| self.tokenizer.decode(&b.ids[1..]))
            .ok_or_else(|| "no translation".into())
    }
}

/// The likeliest next tokens with their log-probabilities. `banned` is the
/// padding token, which the model must never output.
fn best_tokens(logits: &[f32], banned: i32) -> Vec<(i32, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln() + max;
    let mut top: Vec<(i32, f32)> = Vec::with_capacity(BEAMS + 1);
    for (id, &logit) in logits.iter().enumerate() {
        if id as i32 != banned && (top.len() < BEAMS || logit > top[top.len() - 1].1) {
            let at = top.partition_point(|t| t.1 >= logit);
            top.insert(at, (id as i32, logit));
            top.truncate(BEAMS);
        }
    }
    top.into_iter().map(|(id, l)| (id, l - log_sum)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs the model (downloads it): `cargo test translates -- --ignored`
    #[test]
    #[ignore]
    fn translates_sentences() {
        let input = [
            "Et voi nukkua nyt, lähistöllä on hirviöitä.",
            "Kävelin metsään.",
        ];
        let out = translate(&input.map(String::from), &|p| println!("{p}%")).unwrap();
        println!("{out:?}");
        assert!(out[0].contains("sleep") && out[0].contains("monsters"));
        assert!(out[1].contains("walked"));
    }

    /// `WORDS="talossa ja" cargo test translates_words -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn translates_words() {
        let words: Vec<String> = std::env::var("WORDS")
            .expect("set WORDS")
            .split(' ')
            .map(String::from)
            .collect();
        for (fi, en) in words.iter().zip(translate(&words, &|_| ()).unwrap()) {
            println!("{fi} = {en}");
        }
    }
}
