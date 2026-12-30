//! English → Finnish: reads the translation tables on Wiktionary's English
//! pages, which list the Finnish words separately for each meaning.
//!
//! Everything here blocks, so call it from a worker thread.

use crate::dict::{self, Result};
use serde::{Deserialize, Serialize};

/// One meaning of an English word and the Finnish words for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Meaning {
    /// Part of speech, e.g. "noun".
    pub pos: String,
    /// Which meaning this is, e.g. "place of refuge or rest".
    pub gloss: String,
    pub words: Vec<Translation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Translation {
    pub finnish: String,
    /// Usage note such as "colloquial"; often empty.
    pub note: String,
}

/// The Finnish words for an English word or phrase, by meaning. Empty if
/// Wiktionary has none. Results are kept on disk.
pub fn translations(english: &str) -> Result<Vec<Meaning>> {
    dict::cached("english-1", english, || search(english))
}

fn search(english: &str) -> Result<Vec<Meaning>> {
    let mut candidates = candidates(english);
    let mut tried = 0;
    while tried < candidates.len() {
        let title = candidates[tried].clone();
        tried += 1;
        let Some(page) = dict::wikitext(&title)? else {
            continue;
        };
        // Long pages keep some of their tables on a page of their own.
        let subpage = if page.contains(SUBPAGE) {
            dict::wikitext(&format!("{title}/translations"))?
        } else {
            None
        };
        let found = meanings(&page, subpage.as_deref());
        if !found.is_empty() {
            return Ok(found);
        }
        // "chests" → "chest", "color" → "colour". The limit stops loops.
        if let Some(other) = elsewhere(&page)
            && !candidates.contains(&other)
            && candidates.len() < 8
        {
            candidates.insert(tried, other);
        }
    }
    Ok(Vec::new())
}

/// Page titles to try. They are case-sensitive ("home", but "Finland"), and
/// verbs are listed without "to".
fn candidates(english: &str) -> Vec<String> {
    let typed = english.split_whitespace().collect::<Vec<_>>().join(" ");
    let lower = typed.to_lowercase();
    let mut bases = vec![lower.clone()];
    for article in ["to ", "the ", "a ", "an "] {
        if let Some(rest) = lower.strip_prefix(article) {
            bases.push(rest.to_owned());
        }
    }
    let mut out: Vec<String> = Vec::new();
    for title in bases
        .iter()
        .cloned()
        .chain([typed])
        .chain(bases.iter().filter_map(|b| {
            Some(
                b.chars()
                    .next()?
                    .to_uppercase()
                    .chain(b.chars().skip(1))
                    .collect(),
            )
        }))
    {
        if !title.is_empty() && !out.contains(&title) {
            out.push(title);
        }
    }
    out
}

// ---- wikitext --------------------------------------------------------------

/// The lines of the page's English section.
fn english_lines(page: &str) -> impl Iterator<Item = &str> {
    page.lines()
        .map(str::trim)
        .skip_while(|l| *l != "==English==")
        .skip(1)
        .take_while(|l| !(l.starts_with("==") && !l.starts_with("===")))
}

const SUBPAGE: &str = "{{see translation subpage";

/// Headings that say what kind of word the tables below them are for.
const PARTS_OF_SPEECH: [&str; 16] = [
    "noun",
    "proper noun",
    "verb",
    "adjective",
    "adverb",
    "pronoun",
    "preposition",
    "conjunction",
    "interjection",
    "determiner",
    "article",
    "numeral",
    "number",
    "particle",
    "phrase",
    "prepositional phrase",
];

/// Reads the tables in page order. Those on the `subpage` go where the page
/// refers to them, so the main meanings stay first.
fn meanings(page: &str, subpage: Option<&str>) -> Vec<Meaning> {
    let moved = subpage.map(|s| meanings(s, None)).unwrap_or_default();
    let mut out: Vec<Meaning> = Vec::new();
    let mut pos = String::new();
    let mut gloss = None;
    for line in english_lines(page) {
        if line.starts_with("===") {
            let heading = line.trim_matches('=').trim().to_lowercase();
            if PARTS_OF_SPEECH.contains(&heading.as_str()) {
                pos = heading;
            }
        } else if line.starts_with(SUBPAGE) {
            let part = Template::first(line).map(|(t, _)| t.arg(0).to_lowercase());
            let part = part.filter(|p| !p.is_empty()).unwrap_or(pos.clone());
            out.extend(moved.iter().filter(|m| m.pos == part).cloned());
        } else if line.starts_with("{{trans-top") {
            gloss = Template::first(line).map(|(t, _)| plain(t.arg(0)));
        } else if line.starts_with("{{checktrans-top") || line.starts_with("{{trans-bottom") {
            // Unchecked translations aren't good enough to learn from.
            gloss = None;
        } else if let (Some(gloss), Some(list)) = (&gloss, line.strip_prefix("* Finnish:")) {
            let words = finnish_words(list);
            if !words.is_empty() {
                out.push(Meaning {
                    pos: pos.clone(),
                    gloss: gloss.clone(),
                    words,
                });
            }
        }
    }
    out
}

/// Another page this one points to: the singular of a plural, or the
/// spelling that has the translations.
fn elsewhere(page: &str) -> Option<String> {
    english_lines(page).find_map(|line| {
        let start = line.find("{{")?;
        let (t, _) = Template::first(&line[start..])?;
        let target = if t.name == "trans-see" {
            // {{trans-see|meaning|page}}, or just the page
            if t.arg(1).is_empty() {
                t.arg(0)
            } else {
                t.arg(1)
            }
        } else if t.name.ends_with(" of") && t.arg(0) == "en" {
            t.arg(1)
        } else if t.name.starts_with("en-") && t.name.ends_with(" of") {
            t.arg(0)
        } else {
            return None;
        };
        let target = plain(target);
        let target = target.split('#').next()?.trim();
        (!target.is_empty()).then(|| target.to_owned())
    })
}

/// Reads `{{t+|fi|koti}}, {{qualifier|colloquial}} {{t|fi|hima}}`. A note
/// belongs to the words between the same commas.
fn finnish_words(list: &str) -> Vec<Translation> {
    let mut out: Vec<Translation> = Vec::new();
    let mut words: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut rest = list;
    loop {
        if rest.is_empty() || rest.starts_with([',', ';']) {
            let note = notes.join(", ");
            for finnish in words.drain(..) {
                if !out.iter().any(|t| t.finnish == finnish) {
                    out.push(Translation {
                        finnish,
                        note: note.clone(),
                    });
                }
            }
            notes.clear();
            if rest.is_empty() {
                return out;
            }
        }
        if let Some((t, after)) = Template::first(rest) {
            match t.name {
                "t" | "t+" | "tt" | "tt+" if t.arg(0) == "fi" => {
                    let word = plain(t.arg(1));
                    if !word.is_empty() {
                        words.push(word);
                    }
                    notes.extend(["q", "qq"].iter().filter_map(|k| t.named(k)).map(plain));
                }
                "q" | "qualifier" | "qual" | "i" | "gloss" | "sense" => {
                    notes.extend(t.args.iter().map(|a| plain(a)));
                }
                _ => {}
            }
            rest = after;
        } else {
            let mut chars = rest.chars();
            chars.next();
            rest = chars.as_str();
        }
    }
}

/// A `{{name|argument|key=value}}` call.
struct Template<'a> {
    name: &'a str,
    args: Vec<&'a str>,
    named: Vec<(&'a str, &'a str)>,
}

impl<'a> Template<'a> {
    /// Parses the template `s` starts with; also returns the text after it.
    fn first(s: &'a str) -> Option<(Self, &'a str)> {
        let body = s.strip_prefix("{{")?;
        // Bars inside nested templates and links don't separate arguments.
        let mut depth = 0;
        let mut parts = Vec::new();
        let mut start = 0;
        let mut i = 0;
        let bytes = body.as_bytes();
        let end = loop {
            match (bytes.get(i)?, bytes.get(i + 1)) {
                (b'}', Some(b'}')) if depth == 0 => break i,
                (b'{', Some(b'{')) | (b'[', Some(b'[')) => {
                    depth += 1;
                    i += 2;
                }
                (b'}', Some(b'}')) | (b']', Some(b']')) => {
                    depth -= 1;
                    i += 2;
                }
                (b'|', _) if depth == 0 => {
                    parts.push(&body[start..i]);
                    i += 1;
                    start = i;
                }
                _ => i += 1,
            }
        };
        parts.push(&body[start..end]);
        let mut parts = parts.into_iter().map(str::trim);
        let mut template = Template {
            name: parts.next()?,
            args: Vec::new(),
            named: Vec::new(),
        };
        for part in parts {
            match part.split_once('=') {
                Some((k, v)) if !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric()) => {
                    template.named.push((k, v));
                }
                _ => template.args.push(part),
            }
        }
        Some((template, &body[end + 2..]))
    }

    fn arg(&self, i: usize) -> &'a str {
        self.args.get(i).copied().unwrap_or("")
    }

    fn named(&self, key: &str) -> Option<&'a str> {
        self.named.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }
}

/// Wikitext as readable text: `[[ehto|ehdolla]]` → "ehdolla", and templates
/// become their last argument, `{{l|en|house}}` → "house".
fn plain(wikitext: &str) -> String {
    let mut out = String::new();
    let mut rest = wikitext;
    while let Some(c) = rest.chars().next() {
        if let Some((t, after)) = Template::first(rest) {
            out.push_str(&plain(t.args.last().copied().unwrap_or("")));
            rest = after;
        } else if let Some((link, after)) = rest.strip_prefix("[[").and_then(|r| r.split_once("]]"))
        {
            out.push_str(link.rsplit('|').next().unwrap_or(link));
            rest = after;
        } else {
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    dict::strip_html(&out.replace("'''", "").replace("''", ""))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOME: &str = "\
==English==
===Noun===
# A dwelling.
====Derived terms====
====Translations====
{{trans-top-see|id=Q1|house or [[structure]] in which someone lives|domicile|abode}}
* Estonian: {{t+|et|kodu}}
* Finnish: {{tt+|fi|koti}}, {{qualifier|colloquial}} {{tt+|fi|hima}}, {{t+|fi|pyörittää}} {{q|a, b}}
{{trans-bottom}}
{{checktrans-top}}
* Finnish: {{t|fi|väärä}}
{{trans-bottom}}
===Verb===
====Translations====
{{trans-top|to be a candidate}}
* Finnish: {{t|fi|[[olla]] [[ehto|ehdolla]]}}; {{t+|fi|vesi|alt=vedet|p}}
{{trans-bottom}}
==Finnish==
{{trans-top|not English}}
* Finnish: {{t|fi|ei}}";

    #[test]
    fn reads_translation_tables() {
        let words = |m: &Meaning| -> Vec<(String, String)> {
            let pair = |t: &Translation| (t.finnish.clone(), t.note.clone());
            m.words.iter().map(pair).collect()
        };
        let pair = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        let found = meanings(HOME, None);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].pos, "noun");
        assert_eq!(found[0].gloss, "house or structure in which someone lives");
        assert_eq!(
            words(&found[0]),
            [
                pair("koti", ""),
                pair("hima", "colloquial"),
                pair("pyörittää", "a, b")
            ]
        );
        assert_eq!(found[1].pos, "verb");
        assert_eq!(
            words(&found[1]),
            [pair("olla ehdolla", ""), pair("vesi", "")]
        );
    }

    #[test]
    fn puts_subpage_tables_in_their_place() {
        let page = "\
==English==
===Noun===
====Translations====
{{see translation subpage|Noun}}
===Verb===
====Translations====
{{trans-top|to sprinkle}}
* Finnish: {{t+|fi|kastella}}";
        let subpage = "\
==English==
===Noun===
====Translations====
{{trans-top|liquid}}
* Finnish: {{tt+|fi|vesi}}";
        let found = meanings(page, Some(subpage));
        let glosses: Vec<_> = found.iter().map(|m| m.gloss.as_str()).collect();
        assert_eq!(glosses, ["liquid", "to sprinkle"]);
    }

    #[test]
    fn follows_other_pages() {
        let page = |line: &str| elsewhere(&format!("==English==\n===Noun===\n{line}"));
        assert_eq!(page("# {{plural of|en|chest}}").as_deref(), Some("chest"));
        assert_eq!(
            page("{{trans-see|shade|colour#Noun}}").as_deref(),
            Some("colour")
        );
        assert_eq!(page("# {{lb|en|computing}} A thing."), None);
    }

    #[test]
    fn tries_likely_titles() {
        assert_eq!(candidates(" Home "), ["home", "Home"]);
        assert_eq!(candidates("to run"), ["to run", "run", "To run", "Run"]);
    }

    /// Hits the network: `WORDS="home|to run" cargo test translates_english -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn translates_english() {
        let words = std::env::var("WORDS").unwrap_or("home".into());
        for word in words.split('|') {
            std::thread::sleep(std::time::Duration::from_secs(4));
            let found = search(word).unwrap();
            println!("{word}: {} meanings", found.len());
            for m in found.iter().take(3) {
                let words: Vec<_> = m.words.iter().map(|t| t.finnish.as_str()).collect();
                println!("   {} · {}: {}", m.pos, m.gloss, words.join(", "));
            }
        }
    }
}
