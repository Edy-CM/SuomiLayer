//! Adding cards to Anki through the AnkiConnect add-on (code 2055492159).
//!
//! Everything here blocks, so call it from a worker thread.

use crate::audio::Audio;
use crate::config::Config;
use crate::dict::Entry;
use base64::Engine;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::Duration;

pub type Result<T> = std::result::Result<T, String>;

const FIELDS: [&str; 9] = [
    "Lemma",
    "Word",
    "Meaning",
    "Grammar",
    "IPA",
    "Audio",
    "Context",
    "Translation",
    "ContextTranslation",
];

/// Fields added after the first release; see `upgrade_model`.
const NEW_FIELDS: [&str; 2] = ["ContextTranslation", "Translation"];

const TEMPLATE: &str = "Suomi → English";

const FRONT: &str = r#"<div class="lemma">{{Lemma}}</div>"#;

const BACK: &str = r#"{{FrontSide}}
<hr id="answer">
{{#Translation}}<div class="translation">{{Translation}}</div>{{/Translation}}

<div class="label">Pronunciation</div>
<div class="ipa">{{IPA}} {{Audio}}</div>

<div class="label">Dictionary</div>
<div class="meaning">{{Meaning}}</div>
{{#Grammar}}<div class="grammar">{{Word}}: {{Grammar}}</div>{{/Grammar}}

{{#Context}}<div class="label">Example</div>
<div class="context">{{Context}}</div>
<div class="context-translation">{{ContextTranslation}}</div>{{/Context}}"#;

const CSS: &str = r#".card { font-family: sans-serif; font-size: 20px; text-align: center;
  color: #1d1d1f; background: #fafafa; }
.nightMode.card { color: #eee; background: #1e1f24; }
.lemma { font-size: 40px; font-weight: 600; margin: 12px 0; }
.translation { font-size: 32px; font-weight: 600; color: #2f6fd0; margin: 14px 0; }
.nightMode .translation { color: #8fb4ff; }
.label { font-size: 12px; letter-spacing: .08em; text-transform: uppercase;
  opacity: .5; margin: 22px 0 4px; }
.ipa { font-family: serif; font-size: 22px; }
.meaning { text-align: left; display: inline-block; max-width: 640px; }
.meaning ol { margin: 4px 0 8px; }
.grammar { font-size: 15px; opacity: .6; }
.context { font-style: italic; }
.context-translation { opacity: .75; margin-top: 4px; }"#;

#[derive(Debug, PartialEq)]
pub enum Added {
    New,
    AlreadyInDeck,
}

fn invoke(config: &Config, action: &str, params: Value) -> Result<Value> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(15)))
        .build()
        .into();
    let body = json!({ "action": action, "version": 6, "params": params });
    let mut resp = agent
        .post(&config.anki_url)
        .send_json(&body)
        .map_err(|e| match e {
            ureq::Error::ConnectionFailed | ureq::Error::Io(_) | ureq::Error::HostNotFound => {
                "Can't reach AnkiConnect. Is Anki open? If you just installed the add-on, restart Anki."
                    .to_string()
            }
            other => format!("AnkiConnect: {other}"),
        })?;
    let reply: Value = resp
        .body_mut()
        .read_json()
        .map_err(|e| format!("AnkiConnect sent an unexpected reply: {e}"))?;
    match reply.get("error") {
        Some(Value::String(err)) => Err(err.clone()),
        _ => Ok(reply.get("result").cloned().unwrap_or(Value::Null)),
    }
}

/// Words that already have a card, in lower case.
#[derive(Debug, Default)]
pub struct Known {
    /// Dictionary forms, e.g. "talo".
    pub lemmas: HashSet<String>,
    /// The forms seen on screen, e.g. "talossa".
    pub words: HashSet<String>,
}

/// Reads which words are in the deck. Never changes anything in Anki.
pub fn known_words(config: &Config) -> Result<Known> {
    let query = format!(
        "\"deck:{}\" \"note:{}\"",
        config.anki_deck, config.anki_model
    );
    let notes = invoke(config, "notesInfo", json!({ "query": query }))?;
    let mut known = Known::default();
    for note in notes.as_array().into_iter().flatten() {
        let field = |name: &str| {
            let html = note["fields"][name]["value"].as_str().unwrap_or("");
            crate::dict::strip_html(html).to_lowercase()
        };
        known.lemmas.insert(field("Lemma"));
        known.words.insert(field("Word"));
    }
    Ok(known)
}

/// Creates the deck and the note type the first time they're needed.
fn ensure_setup(config: &Config) -> Result<()> {
    let models = invoke(config, "modelNames", json!({}))?;
    let exists = models
        .as_array()
        .is_some_and(|m| m.iter().any(|n| n.as_str() == Some(&config.anki_model)));
    if !exists {
        invoke(
            config,
            "createModel",
            json!({
                "modelName": config.anki_model,
                "inOrderFields": FIELDS,
                "css": CSS,
                "isCloze": false,
                "cardTemplates": [{ "Name": TEMPLATE, "Front": FRONT, "Back": BACK }],
            }),
        )?;
    } else {
        upgrade_model(config)?;
    }
    invoke(config, "createDeck", json!({ "deck": config.anki_deck }))?;
    Ok(())
}

/// Brings a note type from the first release up to date: adds the translation
/// fields, the new card layout, and fills the fields in on existing notes.
/// Does nothing once the fields exist, so the user's own changes are safe.
fn upgrade_model(config: &Config) -> Result<()> {
    let model = &config.anki_model;
    let fields = invoke(config, "modelFieldNames", json!({ "modelName": model }))?;
    let has = |name: &str| {
        fields
            .as_array()
            .is_some_and(|f| f.iter().any(|v| v == name))
    };
    if NEW_FIELDS.iter().all(|f| has(f)) {
        return Ok(());
    }
    for field in NEW_FIELDS.iter().filter(|f| !has(f)) {
        invoke(
            config,
            "modelFieldAdd",
            json!({ "modelName": model, "fieldName": field }),
        )?;
    }
    let templates = json!({ TEMPLATE: { "Front": FRONT, "Back": BACK } });
    invoke(
        config,
        "updateModelTemplates",
        json!({ "model": { "name": model, "templates": templates } }),
    )?;
    invoke(
        config,
        "updateModelStyling",
        json!({ "model": { "name": model, "css": CSS } }),
    )?;

    let query = format!("note:\"{model}\" tag:finnish-overlay");
    let notes = invoke(config, "notesInfo", json!({ "query": query }))?;
    for note in notes.as_array().into_iter().flatten() {
        let meaning = note["fields"]["Meaning"]["value"].as_str().unwrap_or("");
        // The sentence's translation used to be the end of the Meaning field.
        let Some((meaning, sentence)) = meaning
            .strip_suffix("”</i></p>")
            .and_then(|m| m.rsplit_once("<p><i>“"))
        else {
            continue;
        };
        let definitions: Vec<String> = meaning
            .split("<li>")
            .skip(1)
            .filter_map(|item| item.split("</li>").next())
            .map(crate::dict::strip_html)
            .collect();
        let plain = crate::dict::strip_html(sentence);
        let word = meaning_in_sentence(definitions.iter().map(String::as_str), &plain);
        invoke(
            config,
            "updateNoteFields",
            json!({ "note": { "id": note["noteId"], "fields": {
                "Meaning": meaning,
                "ContextTranslation": sentence,
                "Translation": escape(&word.unwrap_or_default()),
            }}}),
        )?;
    }
    Ok(())
}

/// The dictionary meaning that the translated sentence uses: for "tallenna"
/// in "Save and exit", that is "to save" and not "to record".
fn meaning_in_sentence<'a>(
    definitions: impl Iterator<Item = &'a str>,
    sentence: &str,
) -> Option<String> {
    let words = |s: &str| -> Vec<String> {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|w| !w.is_empty())
            .map(String::from)
            .collect()
    };
    // "monster" also matches "monsters", "walk" also "walked".
    let same = |a: &str, b: &str| {
        a == b
            || (a.len() >= 3
                && b.strip_prefix(a)
                    .is_some_and(|end| ["s", "es", "d", "ed", "ing"].contains(&end)))
    };
    let sentence = words(sentence);
    for definition in definitions {
        let is_verb = definition.starts_with("to ");
        for meaning in without_parentheses(definition).split([',', ';']) {
            let meaning = meaning.trim();
            let meaning = meaning.strip_prefix("to ").unwrap_or(meaning);
            let needle = words(meaning);
            let found = !needle.is_empty()
                && needle.len() <= 4
                && sentence
                    .windows(needle.len())
                    .any(|part| needle.iter().zip(part).all(|(a, b)| same(a, b)));
            if found {
                return Some(if is_verb {
                    format!("to {meaning}")
                } else {
                    meaning.to_owned()
                });
            }
        }
    }
    None
}

fn without_parentheses(s: &str) -> String {
    let mut depth = 0;
    s.chars()
        .filter(|c| {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => return depth == 0,
            }
            false
        })
        .collect()
}

/// An example sentence with its English translation, if there is one.
#[derive(Debug, Clone)]
pub struct Example {
    pub finnish: String,
    pub english: Option<String>,
}

/// The short English translation at the top of the card. `typed` is the
/// English word the user started from, if any. `machine` is the
/// translator's result for the word alone, which knows inflected forms but
/// not the subject, so a dictionary meaning found in the sentence wins.
fn word_translation(
    entry: &Entry,
    example: Option<&Example>,
    typed: Option<&str>,
    machine: Option<&str>,
) -> String {
    if let Some(typed) = typed {
        return typed.to_owned();
    }
    let definitions = || {
        entry
            .senses
            .iter()
            .flat_map(|s| &s.definitions)
            .map(String::as_str)
    };
    if let Some(english) = example.and_then(|e| e.english.as_deref())
        && let Some(meaning) = meaning_in_sentence(definitions(), english)
    {
        return meaning;
    }
    if let Some(machine) = machine
        .map(|m| m.trim_end_matches(['.', '!']))
        .filter(|m| !m.is_empty())
    {
        // The translator capitalises like a heading; the dictionary form
        // tells whether the word is really a name.
        let is_name = entry.lemma.starts_with(char::is_uppercase);
        return if is_name || machine.starts_with("I ") || machine.starts_with("I'") {
            machine.to_owned()
        } else {
            machine.to_lowercase()
        };
    }
    definitions()
        .next()
        .map(|d| without_parentheses(d).trim().to_owned())
        .unwrap_or_default()
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The screen line with the looked-up word in bold.
fn context_html(line: &str, word: &str) -> String {
    let escaped = escape(line);
    let w = escape(word);
    match escaped.find(&w) {
        Some(i) => format!("{}<b>{}</b>{}", &escaped[..i], w, &escaped[i + w.len()..]),
        None => escaped,
    }
}

fn meaning_html(entry: &Entry) -> String {
    let mut html = String::new();
    for sense in entry.senses.iter().take(3) {
        let head = if sense.lemma == entry.lemma {
            format!("<i>{}</i>", escape(&sense.pos.to_lowercase()))
        } else {
            format!(
                "<b>{}</b> <i>{}</i>",
                escape(&sense.lemma),
                escape(&sense.pos.to_lowercase())
            )
        };
        html.push_str(&format!("{head}<ol>"));
        for d in sense.definitions.iter().take(5) {
            html.push_str(&format!("<li>{}</li>", escape(d)));
        }
        html.push_str("</ol>");
    }
    html
}

/// Adds a card for `entry`. `example` is the sentence the word came from and
/// `machine` the translator's result for the word on its own.
pub fn add_card(
    config: &Config,
    entry: &Entry,
    example: Option<&Example>,
    typed: Option<&str>,
    machine: Option<&str>,
    audio: Option<&Audio>,
) -> Result<Added> {
    ensure_setup(config)?;

    let mut note = json!({
        "deckName": config.anki_deck,
        "modelName": config.anki_model,
        "fields": {
            "Lemma": escape(&entry.lemma),
            "Word": escape(&entry.word),
            "Meaning": meaning_html(entry),
            "Grammar": escape(&entry.forms.join("; ")),
            "IPA": escape(entry.ipa.as_deref().unwrap_or("")),
            "Context": example.map(|e| context_html(&e.finnish, &entry.word)).unwrap_or_default(),
            "Translation": escape(&word_translation(entry, example, typed, machine)),
            "ContextTranslation": escape(example.and_then(|e| e.english.as_deref()).unwrap_or("")),
        },
        "options": { "allowDuplicate": false, "duplicateScope": "deck" },
        "tags": ["finnish-overlay"],
    });
    if let Some(audio) = audio {
        let safe: String = entry
            .lemma
            .chars()
            .map(|c| if c.is_alphanumeric() { c } else { '_' })
            .collect();
        let kind = if audio.recorded { "rec" } else { "voice" };
        note["audio"] = json!([{
            "data": base64::engine::general_purpose::STANDARD.encode(&audio.bytes),
            "filename": format!("finnish-overlay_{safe}_{kind}.{}", audio.ext),
            "fields": ["Audio"],
        }]);
    }

    match invoke(config, "addNote", json!({ "note": note })) {
        Ok(_) => Ok(Added::New),
        Err(e) if e.contains("duplicate") => Ok(Added::AlreadyInDeck),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adds a real card, so point it at a throwaway Anki profile:
    /// `ANKI_URL=http://127.0.0.1:8766 cargo test adds_card -- --ignored`
    #[test]
    #[ignore]
    fn adds_card_to_anki() {
        let config = Config {
            anki_url: std::env::var("ANKI_URL").expect("set ANKI_URL"),
            ..Config::default()
        };
        let entry = crate::dict::lookup("talossa").unwrap().expect("entry");
        let audio = crate::audio::speak("talo", &config, &|_| ()).unwrap();
        let add = || {
            let example = Example {
                finnish: "Olet talossa.".into(),
                english: Some("You're in the house.".into()),
            };
            add_card(
                &config,
                &entry,
                Some(&example),
                None,
                Some("House"),
                Some(&audio),
            )
        };
        assert!(!known_words(&config).unwrap().lemmas.contains("talo"));
        assert_eq!(add(), Ok(Added::New));
        assert_eq!(add(), Ok(Added::AlreadyInDeck));
        let known = known_words(&config).unwrap();
        assert!(known.lemmas.contains("talo") && known.words.contains("talossa"));
    }

    #[test]
    fn picks_the_meaning_used_in_the_sentence() {
        let pick = |definitions: &[&str], s| meaning_in_sentence(definitions.iter().copied(), s);
        let tallentaa = [
            "to record, capture (make a record)",
            "to save, file (write data)",
        ];
        assert_eq!(
            pick(&tallentaa, "Save and exit the main menu").as_deref(),
            Some("to save")
        );
        assert_eq!(
            pick(&["monster (beast)"], "There are monsters.").as_deref(),
            Some("monster")
        );
        assert_eq!(pick(&["and"], "The sand is here."), None);
    }

    #[test]
    fn bolds_word_in_context() {
        assert_eq!(
            context_html("Olet talossa.", "talossa"),
            "Olet <b>talossa</b>."
        );
        assert_eq!(context_html("a < b", "c"), "a &lt; b");
    }
}
