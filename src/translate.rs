//! Offline translation of whole sentences with the OPUS-MT models by
//! Helsinki-NLP: a small one into English (Apache-2.0) and a large one into
//! Finnish (CC-BY 4.0), where mistakes would be learned. Each is downloaded
//! once, the first time it is needed; after that nothing leaves the computer.
//!
//! Everything here blocks, so call it from a worker thread.

use crate::marian;
use crate::models::{self, ModelFile};
use rten::{Model, NodeId};
use rten_tensor::NdTensor;
use rten_tensor::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub type Result<T> = std::result::Result<T, String>;

const BEAMS: usize = 4;
const WORD_START: char = '▁';

/// Pinned, so an update of the repository can't change the files unnoticed.
const SOURCE: &str =
    "https://huggingface.co/Xenova/opus-mt-fi-en/resolve/a623e4812687be788e3ab720c8a950ab64704793";

const FILES: [ModelFile; 3] = [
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

/// The large English → Finnish model, also pinned.
const TO_FINNISH: &str = "opus-mt-tc-big-en-fi";
const TO_FINNISH_SOURCE: &str = "https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-fi/resolve/d44e257d0a56cf302fbc34ce27551baa8ffad81b";
const TO_FINNISH_WEIGHTS: &str = "model.safetensors";
const TO_FINNISH_FILES: [ModelFile; 3] = [
    (
        "source.spm",
        "source.spm",
        797_685,
        "a4eeca5b2be408db6354e253f879a314dff03a08742530272bd4461336df2417",
    ),
    (
        "vocab.json",
        "vocab.json",
        1_460_003,
        "f68e1abac509ab7c485f342b1dc964d0056088c2e3bf25366fee72de8c7a2f3d",
    ),
    (
        TO_FINNISH_WEIGHTS,
        TO_FINNISH_WEIGHTS,
        471_334_730,
        "3952afc9376069a5e6b7057d41c531b0da8de0b65d5ae9f0db012b03709fe58b",
    ),
];

type Loaded = Mutex<Option<Arc<Translator>>>;

/// Returns the model, loading it the first time and keeping it in memory.
fn keep(loaded: &Loaded, load: impl FnOnce() -> Result<Translator>) -> Result<Arc<Translator>> {
    let mut loaded = loaded.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(translator) = &*loaded {
        return Ok(translator.clone());
    }
    let translator = Arc::new(load()?);
    *loaded = Some(translator.clone());
    Ok(translator)
}

fn load_to_finnish(progress: &dyn Fn(u64)) -> Result<Translator> {
    let dir = models::folder(TO_FINNISH);
    let ready = |name: &str| dir.join(name).exists();
    if ready("encoder.onnx") && ready("decoder.onnx") {
        let small = &TO_FINNISH_FILES[..2];
        models::fetch(TO_FINNISH, TO_FINNISH_SOURCE, small, progress)?;
    } else {
        models::fetch(TO_FINNISH, TO_FINNISH_SOURCE, &TO_FINNISH_FILES, progress)?;
        let weights = dir.join(TO_FINNISH_WEIGHTS);
        marian::convert(&weights, &dir)?;
        // The converted files replace it.
        let _ = std::fs::remove_file(weights);
    }
    let tokenizer = Tokenizer::from_sentencepiece(&dir)?;
    Translator::load(&dir, tokenizer, "encoder.onnx", "decoder.onnx")
}

/// Translates Finnish sentences into English. `progress` gets the percentage
/// while the model is being downloaded.
pub fn translate(sentences: &[String], progress: &dyn Fn(u64)) -> Result<Vec<String>> {
    static LOADED: Loaded = Mutex::new(None);
    let translator = keep(&LOADED, || {
        let dir = models::fetch("opus-mt-fi-en", SOURCE, &FILES, progress)?;
        let tokenizer = Tokenizer::from_hugging_face(&dir.join("tokenizer.json"))?;
        Translator::load(
            &dir,
            tokenizer,
            "encoder_model_quantized.onnx",
            "decoder_model_quantized.onnx",
        )
    })?;
    sentences.iter().map(|s| translator.sentence(s)).collect()
}

/// Translates English sentences into Finnish.
pub fn to_finnish(sentences: &[String], progress: &dyn Fn(u64)) -> Result<Vec<String>> {
    static LOADED: Loaded = Mutex::new(None);
    let translator = keep(&LOADED, || load_to_finnish(progress))?;
    sentences.iter().map(|s| translator.sentence(s)).collect()
}

/// SentencePiece "unigram" tokenizer: splits a word into the most probable
/// pieces.
struct Tokenizer {
    pieces: Vec<String>,
    /// Pieces of source text, with their numbers and log-probabilities.
    scores: HashMap<String, (i32, f32)>,
    longest: usize,
    unknown_score: f32,
    end: i32,
    unknown: i32,
    /// Also what a translation starts from.
    padding: i32,
}

impl Tokenizer {
    /// `pieces` is the vocabulary in order, `scored` the source pieces.
    fn new(pieces: Vec<String>, scored: impl Iterator<Item = (String, f32)>) -> Result<Self> {
        let ids: HashMap<&str, i32> = pieces.iter().map(String::as_str).zip(0..).collect();
        let id = |piece: &str| {
            ids.get(piece)
                .copied()
                .ok_or_else(|| format!("vocabulary has no {piece}"))
        };
        let (end, unknown, padding) = (id("</s>")?, id("<unk>")?, id("<pad>")?);
        let mut scores = HashMap::new();
        let (mut longest, mut lowest) = (1, 0f32);
        for (piece, score) in scored {
            longest = longest.max(piece.chars().count());
            lowest = lowest.min(score);
            let id = ids.get(piece.as_str()).copied().unwrap_or(unknown);
            scores.insert(piece, (id, score));
        }
        Ok(Self {
            pieces,
            scores,
            longest,
            unknown_score: lowest - 10.0,
            end,
            unknown,
            padding,
        })
    }

    /// Reads Hugging Face's `tokenizer.json`.
    fn from_hugging_face(path: &Path) -> Result<Self> {
        let json = read_json(path)?;
        let vocab = json["model"]["vocab"]
            .as_array()
            .ok_or("tokenizer has no vocabulary")?;
        let scored = vocab
            .iter()
            .map(|item| Some((item[0].as_str()?.to_owned(), item[1].as_f64()? as f32)))
            .collect::<Option<Vec<_>>>()
            .ok_or("bad vocabulary entry")?;
        let pieces = scored.iter().map(|(piece, _)| piece.clone()).collect();
        Self::new(pieces, scored.into_iter())
    }

    /// Reads the original files: `source.spm` has the pieces' scores,
    /// `vocab.json` their numbers.
    fn from_sentencepiece(dir: &Path) -> Result<Self> {
        let vocab = read_json(&dir.join("vocab.json"))?;
        let vocab = vocab.as_object().ok_or("bad vocabulary")?;
        let mut pieces = vec![String::new(); vocab.len()];
        for (piece, id) in vocab {
            let id = id.as_u64().ok_or("bad vocabulary entry")? as usize;
            *pieces.get_mut(id).ok_or("bad vocabulary entry")? = piece.clone();
        }
        let model = std::fs::read(dir.join("source.spm")).map_err(|e| e.to_string())?;
        let scored = sentencepieces(&model).ok_or("damaged source.spm")?;
        Self::new(pieces, scored.into_iter())
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        let text = text.replace(['’', '‘'], "'").replace(['“', '”'], "\"");
        let mut ids = Vec::new();
        for word in text.split_whitespace() {
            let chars: Vec<char> = std::iter::once(WORD_START).chain(word.chars()).collect();
            // best[i]: score, start and id of the best last piece ending at i.
            let mut best = vec![(f32::NEG_INFINITY, 0, self.unknown); chars.len() + 1];
            best[0].0 = 0.0;
            for end in 1..=chars.len() {
                for start in end.saturating_sub(self.longest)..end {
                    let piece: String = chars[start..end].iter().collect();
                    let (id, score) = match self.scores.get(&piece) {
                        Some(found) => *found,
                        None if end - start == 1 => (self.unknown, self.unknown_score),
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
        ids.push(self.end);
        ids
    }

    fn decode(&self, ids: &[i32]) -> String {
        let text: String = ids
            .iter()
            .filter(|&&id| ![self.end, self.unknown, self.padding].contains(&id))
            .filter_map(|&id| self.pieces.get(id as usize))
            .map(String::as_str)
            .collect();
        text.replace(WORD_START, " ").trim().to_owned()
    }
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// The ordinary pieces and scores in a SentencePiece model, which is a
/// protobuf message: field 1 repeats {1: piece, 2: score, 3: type}.
fn sentencepieces(model: &[u8]) -> Option<Vec<(String, f32)>> {
    enum Value<'a> {
        Number(u64),
        Bytes(&'a [u8]),
    }
    fn varint(data: &mut &[u8]) -> Option<u64> {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let (&byte, rest) = data.split_first()?;
            *data = rest;
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Some(value);
            }
        }
        None
    }
    fn field<'a>(data: &mut &'a [u8]) -> Option<(u64, Value<'a>)> {
        let key = varint(data)?;
        let length = match key & 7 {
            0 => return Some((key >> 3, Value::Number(varint(data)?))),
            1 => 8,
            2 => varint(data)? as usize,
            5 => 4,
            _ => return None,
        };
        let (bytes, rest) = data.split_at_checked(length)?;
        *data = rest;
        Some((key >> 3, Value::Bytes(bytes)))
    }

    let mut out = Vec::new();
    let mut rest = model;
    while !rest.is_empty() {
        let (1, Value::Bytes(mut item)) = field(&mut rest)? else {
            continue;
        };
        let (mut piece, mut score, mut kind) = ("", 0.0, 1);
        while !item.is_empty() {
            match field(&mut item)? {
                (1, Value::Bytes(b)) => piece = std::str::from_utf8(b).ok()?,
                (2, Value::Bytes(b)) => score = f32::from_le_bytes(b.try_into().ok()?),
                (3, Value::Number(n)) => kind = n,
                _ => {}
            }
        }
        // The others stand for unknown text, the end, and so on.
        if kind == 1 {
            out.push((piece.to_owned(), score));
        }
    }
    Some(out)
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
    fn load(dir: &Path, tokenizer: Tokenizer, encoder: &str, decoder: &str) -> Result<Self> {
        let model =
            |name: &str| Model::load_file(dir.join(name)).map_err(|e| format!("{name}: {e}"));
        Ok(Self {
            tokenizer,
            encoder: model(encoder)?,
            decoder: model(decoder)?,
        })
    }

    /// Translates one sentence.
    fn sentence(&self, text: &str) -> Result<String> {
        let mut source = self.tokenizer.encode(text);
        if source.len() > 200 {
            source.truncate(199);
            source.push(self.tokenizer.end);
        }
        let length = source.len();
        let input = NdTensor::from_data([1, length], source);
        let mask = NdTensor::from_data([1, length], vec![1i32; length]);
        let mut inputs = vec![(node(&self.encoder, "input_ids")?, input.view().into())];
        // Nothing is ever masked here, and our own conversion has no mask.
        if let Ok(id) = self.encoder.node_id("attention_mask") {
            inputs.push((id, mask.view().into()));
        }
        let output = node(&self.encoder, "last_hidden_state")?;
        let [hidden] = self
            .encoder
            .run_n(inputs, [output], None)
            .map_err(|e| e.to_string())?;
        let hidden: NdTensor<f32, 3> =
            hidden.try_into().map_err(|_| "unexpected encoder output")?;

        let start = self.tokenizer.padding;
        let mut beams = vec![Beam {
            ids: vec![start],
            score: 0.0,
        }];
        let mut finished: Vec<Beam> = Vec::new();
        let normalized = |b: &Beam| b.score / b.ids.len() as f32;

        for _ in 0..(length * 2 + 10).min(marian::MAX_TOKENS) {
            let count = beams.len();
            let step = beams[0].ids.len();
            let ids: Vec<i32> = beams.iter().flat_map(|b| b.ids.iter().copied()).collect();
            let ids = NdTensor::from_data([count, step], ids);
            let width = hidden.size(2);
            let states = hidden.view().broadcast([count, length, width]).to_tensor();
            let mask = NdTensor::from_data([count, length], vec![1i32; count * length]);
            let mut inputs = vec![
                (node(&self.decoder, "input_ids")?, ids.view().into()),
                (
                    node(&self.decoder, "encoder_hidden_states")?,
                    states.view().into(),
                ),
            ];
            if let Ok(id) = self.decoder.node_id("encoder_attention_mask") {
                inputs.push((id, mask.view().into()));
            }
            let output = node(&self.decoder, "logits")?;
            let [logits] = self
                .decoder
                .run_n(inputs, [output], None)
                .map_err(|e| e.to_string())?;
            let logits: NdTensor<f32, 3> =
                logits.try_into().map_err(|_| "unexpected decoder output")?;

            // Some models score every position; the last one is the next token.
            let last = logits.size(1) - 1;
            let mut next: Vec<Beam> = Vec::new();
            for (b, beam) in beams.iter().enumerate() {
                let row: Vec<f32> = logits.slice((b, last)).iter().copied().collect();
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
                if beam.ids.last() == Some(&self.tokenizer.end) {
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

    /// Reads English lines: `INPUT=file cargo test --release writes_finnish -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn writes_finnish() {
        let text = std::env::var("INPUT")
            .map(|file| std::fs::read_to_string(file).unwrap())
            .unwrap_or("I want to go home.".into());
        let lines: Vec<String> = text.lines().map(String::from).collect();
        to_finnish(&lines[..1], &|_| ()).unwrap();
        let start = std::time::Instant::now();
        let out = to_finnish(&lines, &|_| ()).unwrap();
        for (en, fi) in lines.iter().zip(&out) {
            println!("{en:62} {fi}");
        }
        println!("{:?} each", start.elapsed() / lines.len() as u32);
        if text.starts_with("I want to go home.") {
            assert_eq!(out[0], "Haluan mennä kotiin.");
        }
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
