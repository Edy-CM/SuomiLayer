//! Word lookups on English Wiktionary: meanings, the base form of inflected
//! words ("talossa" → "talo"), IPA, and native-speaker recordings.
//!
//! Everything here blocks, so call it from a worker thread.

use crate::config::cache_dir;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;

pub type Result<T> = std::result::Result<T, String>;

const USER_AGENT: &str = "finnish-overlay/0.1 (Finnish learning overlay)";
const REST: &str = "https://en.wiktionary.org/api/rest_v1/page/definition/";
const API: &str = "https://en.wiktionary.org/w/api.php";

/// Meanings of one headword under one part of speech.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sense {
    pub lemma: String,
    pub pos: String,
    pub definitions: Vec<String>,
    /// (Finnish example, English translation if any)
    pub examples: Vec<(String, Option<String>)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    /// The word as it appeared on screen.
    pub word: String,
    /// The dictionary form used for the card (the first base form found).
    pub lemma: String,
    /// Grammar notes for inflected words, e.g. "inessive singular of talo".
    pub forms: Vec<String>,
    pub senses: Vec<Sense>,
    pub ipa: Option<String>,
}

impl Entry {
    pub fn wiktionary_url(&self) -> String {
        format!(
            "https://en.wiktionary.org/wiki/{}#Finnish",
            self.lemma.replace(' ', "_")
        )
    }
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .user_agent(USER_AGENT)
        .http_status_as_error(false)
        .build()
        .into()
}

fn encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char)
            }
            b' ' => out.push('_'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn get_json<T: for<'de> Deserialize<'de>>(agent: &ureq::Agent, url: &str) -> Result<Option<T>> {
    let mut attempts = 0;
    let mut resp = loop {
        let resp = agent
            .get(url)
            .call()
            .map_err(|e| format!("network error: {e}"))?;
        // Wiktionary throttles bursts of requests and says how long to wait.
        if resp.status().as_u16() == 429 && attempts < 2 {
            let wait = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(5);
            if wait <= 30 {
                attempts += 1;
                std::thread::sleep(Duration::from_secs(wait));
                continue;
            }
        }
        break resp;
    };
    match resp.status().as_u16() {
        200 => resp
            .body_mut()
            .read_json()
            .map(Some)
            .map_err(|e| format!("unexpected Wiktionary reply: {e}")),
        404 => Ok(None),
        429 => Err("Wiktionary is busy (too many requests); try again in a minute".into()),
        code => Err(format!("Wiktionary answered HTTP {code}")),
    }
}

// ---- REST definition endpoint ------------------------------------------

#[derive(Deserialize)]
struct RestUsage {
    #[serde(rename = "partOfSpeech")]
    part_of_speech: String,
    definitions: Vec<RestDefinition>,
}

#[derive(Deserialize)]
struct RestDefinition {
    definition: String,
    #[serde(default, rename = "parsedExamples")]
    parsed_examples: Vec<RestExample>,
    #[serde(default)]
    examples: Vec<String>,
}

#[derive(Deserialize)]
struct RestExample {
    example: String,
    translation: Option<String>,
}

/// Raw Finnish definitions of one page: (part of speech, definitions).
fn finnish_usages(agent: &ureq::Agent, title: &str) -> Result<Vec<RestUsage>> {
    let url = format!("{REST}{}", encode(title));
    let by_lang: Option<HashMap<String, Vec<RestUsage>>> = get_json(agent, &url)?;
    Ok(by_lang.and_then(|mut m| m.remove("fi")).unwrap_or_default())
}

/// For a "form of" definition, the linked base form, e.g. "talo" in
/// `inessive singular of <a title="talo">talo</a>`.
fn form_of_target(html: &str) -> Option<String> {
    if !html.contains("form-of-definition") {
        return None;
    }
    let link = &html[html.find("form-of-definition-link")?..];
    let title = &link[link.find("title=\"")? + 7..];
    let title = &title[..title.find('"')?];
    Some(decode_entities(title))
}

/// HTML to plain text: drops tags and decodes common entities.
pub fn strip_html(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    let text = decode_entities(&out);
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&#32;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&amp;", "&")
}

fn to_sense(lemma: &str, usage: &RestUsage) -> Option<Sense> {
    let mut definitions = Vec::new();
    let mut examples = Vec::new();
    for d in &usage.definitions {
        // Grammar notes, not meanings: "inflection of tallentaa: …" and the
        // items of that list, which are repeated without a link.
        if d.definition.contains("form-of-definition") {
            continue;
        }
        let text = strip_html(&d.definition);
        if text.is_empty() {
            continue;
        }
        definitions.push(text);
        if d.parsed_examples.is_empty() {
            examples.extend(d.examples.iter().map(|e| (strip_html(e), None)));
        } else {
            examples.extend(d.parsed_examples.iter().map(|e| {
                (
                    strip_html(&e.example),
                    e.translation.as_deref().map(strip_html),
                )
            }));
        }
    }
    examples.retain(|(e, _)| !e.is_empty());
    (!definitions.is_empty()).then(|| Sense {
        lemma: lemma.to_string(),
        pos: usage.part_of_speech.clone(),
        definitions,
        examples,
    })
}

// ---- IPA and recordings --------------------------------------------------

#[derive(Deserialize)]
struct Expand {
    expandtemplates: ExpandInner,
}
#[derive(Deserialize)]
struct ExpandInner {
    wikitext: String,
}

/// Finnish spelling is regular, so Wiktionary's {{fi-pronunciation}}
/// template produces IPA for any word, even without a page.
fn ipa(agent: &ureq::Agent, lemma: &str) -> Option<String> {
    let url = format!(
        "{API}?action=expandtemplates&format=json&formatversion=2&prop=wikitext\
         &text=%7B%7Bfi-pronunciation%7D%7D&title={}",
        encode(lemma)
    );
    let expanded: Expand = get_json(agent, &url).ok()??;
    let text = expanded.expandtemplates.wikitext;
    let start = text.find("class=\"IPA")?;
    let span = &text[start..];
    let span = &span[span.find('>')? + 1..];
    let ipa = strip_html(&span[..span.find("</span>")?]);
    (!ipa.is_empty()).then_some(ipa)
}

#[derive(Deserialize)]
struct Parse {
    parse: ParseImages,
}
#[derive(Deserialize)]
struct ParseImages {
    images: Vec<String>,
}

#[derive(Deserialize)]
struct Query {
    query: QueryPages,
}
#[derive(Deserialize)]
struct QueryPages {
    pages: Vec<QueryPage>,
}
#[derive(Deserialize)]
struct QueryPage {
    #[serde(default)]
    imageinfo: Vec<ImageInfo>,
}
#[derive(Deserialize)]
struct ImageInfo {
    url: String,
}

/// URL of a Finnish recording ("Fi-<word>.ogg" and similar) on the word's
/// Wiktionary page, if there is one. Fetched only when audio is needed.
pub fn recording_url(title: &str) -> Option<String> {
    let agent = &agent();
    let url = format!(
        "{API}?action=parse&format=json&formatversion=2&prop=images&page={}",
        encode(title)
    );
    let parsed: Parse = get_json(agent, &url).ok()??;
    let file = parsed.parse.images.into_iter().find(|f| {
        let lower = f.to_lowercase();
        lower.starts_with("fi-")
            && [".ogg", ".oga", ".opus", ".wav", ".mp3", ".flac"]
                .iter()
                .any(|ext| lower.ends_with(ext))
    })?;
    let url = format!(
        "{API}?action=query&format=json&formatversion=2&prop=imageinfo&iiprop=url&titles=File:{}",
        encode(&file)
    );
    let query: Query = get_json(agent, &url).ok()??;
    query
        .query
        .pages
        .into_iter()
        .next()?
        .imageinfo
        .into_iter()
        .next()
        .map(|i| i.url)
}

// ---- Public API ------------------------------------------------------------

/// Returns the result for `word` kept on disk in `folder`, or runs `fetch`
/// and keeps what it returns. Rename the folder when results improve, so old
/// ones are refetched.
pub fn cached<T: Serialize + for<'de> Deserialize<'de>>(
    folder: &str,
    word: &str,
    fetch: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let dir = cache_dir().join(folder);
    let _ = std::fs::create_dir_all(&dir);
    let file = dir.join(format!("{}.json", encode(word)));
    if let Some(cached) = std::fs::read(&file)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
    {
        return Ok(cached);
    }
    let result = fetch()?;
    if let Ok(json) = serde_json::to_vec(&result) {
        let _ = std::fs::write(&file, json);
    }
    Ok(result)
}

/// Looks up a word as seen on screen. Returns `Ok(None)` if Wiktionary has
/// no Finnish entry for it. Results are kept on disk, so repeated words
/// don't touch the network.
pub fn lookup(word: &str) -> Result<Option<Entry>> {
    cached("lookups-4", word, || lookup_online(word))
}

/// The likeliest base form of a word without a page of its own, and what to
/// tell the user about it. For a compound word whose own base form has no
/// page either, it is the last part: "päävalikkoon" → "valikko".
fn guess_base(agent: &ureq::Agent, word: &str) -> Result<Option<(String, String)>> {
    if let Some(base) = existing_page(agent, crate::forms::base_forms(word))? {
        return Ok(Some((base.clone(), format!("probably a form of {base}"))));
    }
    let mut tails = Vec::new();
    for (head, guesses) in crate::forms::compound_tails(word) {
        // The tail as it is and its likeliest base forms.
        for guess in guesses.into_iter().take(6) {
            tails.push((head.clone(), guess));
        }
    }
    tails.truncate(MOST_TITLES);
    let guesses = tails.iter().map(|(_, g)| g.clone()).collect();
    Ok(existing_page(agent, guesses)?.map(|tail| {
        let head = tails
            .iter()
            .find(|(_, g)| *g == tail)
            .map_or("", |(h, _)| h);
        let note = format!("compound word: {head}- + {tail} (“{word}”)");
        (tail, note)
    }))
}

/// Wiktionary answers about this many titles at once.
const MOST_TITLES: usize = 50;

/// The first of `guesses` that is a Finnish page on Wiktionary.
fn existing_page(agent: &ureq::Agent, guesses: Vec<String>) -> Result<Option<String>> {
    #[derive(Deserialize)]
    struct Reply {
        query: Option<Pages>,
    }
    #[derive(Deserialize)]
    struct Pages {
        pages: Vec<Page>,
    }
    #[derive(Deserialize)]
    struct Page {
        title: String,
        /// Only the ones asked for, so any means the page is Finnish.
        #[serde(default)]
        categories: Vec<serde_json::Value>,
    }
    let guesses: Vec<String> = guesses.into_iter().take(MOST_TITLES).collect();
    if guesses.is_empty() {
        return Ok(None);
    }
    let titles: Vec<String> = guesses.iter().map(|g| encode(g)).collect();
    let url = format!(
        "{API}?action=query&format=json&formatversion=2&prop=categories&cllimit=max\
         &clcategories=Category:Finnish_lemmas%7CCategory:Finnish_non-lemma_forms&titles={}",
        titles.join("%7C")
    );
    let reply: Option<Reply> = get_json(agent, &url)?;
    let pages = reply.and_then(|r| r.query).map_or(Vec::new(), |q| q.pages);
    let exists = |guess: &String| {
        pages
            .iter()
            .any(|p| p.title == *guess && !p.categories.is_empty())
    };
    Ok(guesses.into_iter().find(exists))
}

/// The source text of a Wiktionary page, or `None` if there is no such page.
pub fn wikitext(title: &str) -> Result<Option<String>> {
    #[derive(Deserialize)]
    struct Reply {
        parse: Option<Page>,
    }
    #[derive(Deserialize)]
    struct Page {
        wikitext: String,
    }
    let url = format!(
        "{API}?action=parse&format=json&formatversion=2&prop=wikitext&redirects=1&page={}",
        encode(title)
    );
    let reply: Option<Reply> = get_json(&agent(), &url)?;
    Ok(reply.and_then(|r| r.parse).map(|p| p.wikitext))
}

fn lookup_online(word: &str) -> Result<Option<Entry>> {
    let agent = agent();

    // Pages are case-sensitive: try "talossa" before "Talossa" for a word
    // that started a sentence, but keep proper nouns working.
    let lower = word.to_lowercase();
    let mut title = lower.clone();
    let mut usages = finnish_usages(&agent, &lower)?;
    if usages.is_empty() && lower != word {
        title = word.to_string();
        usages = finnish_usages(&agent, word)?;
    }
    let mut forms = Vec::new();
    if usages.is_empty() {
        let Some((base, note)) = guess_base(&agent, &lower)? else {
            return Ok(None);
        };
        usages = finnish_usages(&agent, &base)?;
        if usages.is_empty() {
            return Ok(None);
        }
        forms.push(note);
        title = base;
    }

    let mut lemmas: Vec<String> = Vec::new();
    let mut senses = Vec::new();
    for usage in &usages {
        for d in &usage.definitions {
            if let Some(target) = form_of_target(&d.definition) {
                let note = strip_html(&d.definition.replace("</li>\n<li", "</li>; <li"));
                if !forms.contains(&note) {
                    forms.push(note);
                }
                if !lemmas.contains(&target) {
                    lemmas.push(target);
                }
            }
        }
        senses.extend(to_sense(&title, usage));
    }

    // Meanings of the base forms (at most two, e.g. "tuli" is both "fire"
    // and a form of "tulla").
    for lemma in lemmas.iter().filter(|l| **l != title).take(2) {
        for usage in finnish_usages(&agent, lemma)? {
            senses.extend(to_sense(lemma, &usage));
        }
    }

    // A word with its own meanings is its own dictionary form; otherwise the
    // card is about the base form.
    let lemma = if senses.iter().any(|s| s.lemma == title) || lemmas.is_empty() {
        title.clone()
    } else {
        lemmas[0].clone()
    };

    Ok(Some(Entry {
        word: word.to_string(),
        ipa: ipa(&agent, &lemma),
        lemma,
        forms,
        senses,
    }))
}

/// Downloads a file (used for recordings).
pub fn download(url: &str) -> Result<Vec<u8>> {
    let mut resp = agent()
        .get(url)
        .call()
        .map_err(|e| format!("download failed: {e}"))?;
    if resp.status().as_u16() != 200 {
        return Err(format!("download failed: HTTP {}", resp.status()));
    }
    resp.body_mut()
        .with_config()
        .limit(20 * 1024 * 1024)
        .read_to_vec()
        .map_err(|e| format!("download failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_form_of_target() {
        let html = r#"<span class="form-of-definition use-with-mention"><a title="w:inessive case">inessive</a> singular of <span class="form-of-definition-link"><i lang="fi"><a href="/wiki/talo#Finnish" title="talo">talo</a></i></span></span>"#;
        assert_eq!(form_of_target(html).as_deref(), Some("talo"));
        assert_eq!(strip_html(html), "inessive singular of talo");
        assert_eq!(form_of_target("<a title=\"house\">house</a>"), None);
    }

    #[test]
    fn encodes_titles() {
        assert_eq!(
            encode("hyvää päivää"),
            "hyv%C3%A4%C3%A4_p%C3%A4iv%C3%A4%C3%A4"
        );
    }

    /// Checks "form base" lines: `FORMS=file cargo test finds_bases -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn finds_bases() {
        let text = std::fs::read_to_string(std::env::var("FORMS").expect("set FORMS")).unwrap();
        let (mut right, mut wrong, mut none) = (0, 0, 0);
        for (form, base) in text.lines().filter_map(|l| l.split_once(' ')) {
            std::thread::sleep(Duration::from_secs(4));
            match existing_page(&agent(), crate::forms::base_forms(form)).unwrap() {
                Some(b) if base.split('|').any(|ok| ok == b) => right += 1,
                Some(b) => {
                    wrong += 1;
                    println!("{form}: {b}, not {base}");
                }
                None => {
                    none += 1;
                    println!("{form}: nothing, not {base}");
                }
            }
        }
        println!("{right} right, {wrong} wrong, {none} not found");
    }

    /// Hits the network: `cargo test -- --ignored`
    #[test]
    #[ignore]
    fn looks_up_inflected_word() {
        let e = lookup_online("Talossa").unwrap().expect("entry");
        assert_eq!(e.lemma, "talo");
        assert!(e.forms.iter().any(|f| f.contains("inessive")));
        assert!(
            e.senses
                .iter()
                .any(|s| s.definitions.iter().any(|d| d.contains("house")))
        );
        assert_eq!(e.ipa.as_deref(), Some("/ˈtɑlo/"));
    }

    /// Looks up every word of the lines in `TEXT` (a file), as the panel does:
    /// `TEXT=file cargo test finds_sentence_words -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn finds_sentence_words() {
        let text = std::fs::read_to_string(std::env::var("TEXT").expect("set TEXT")).unwrap();
        let (mut found, mut missing) = (0, Vec::new());
        for word in text.split_whitespace().filter_map(crate::text::clean_word) {
            std::thread::sleep(Duration::from_millis(700));
            match lookup(&word) {
                Ok(Some(e)) => {
                    found += 1;
                    println!("ok       {word} -> {}", e.lemma);
                }
                Ok(None) => {
                    println!("MISSING  {word}");
                    missing.push(word);
                }
                Err(e) => println!("ERROR    {word}: {e}"),
            }
        }
        println!("{found} found, {} missing: {missing:?}", missing.len());
    }

    /// Prints lookups for a few tricky words: `cargo test show_samples -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn show_samples() {
        for w in ["tuli", "kävelin", "Hyvää", "creeperit", "esineet"] {
            std::thread::sleep(Duration::from_secs(2));
            match lookup_online(w) {
                Ok(Some(e)) => println!(
                    "{w} → {} | {:?} | {:?} | rec={:?}\n   {:?}",
                    e.lemma,
                    e.forms,
                    e.ipa,
                    recording_url(&e.lemma),
                    e.senses
                        .iter()
                        .map(|s| (&s.lemma, &s.pos, s.definitions.first()))
                        .collect::<Vec<_>>()
                ),
                other => println!("{w} → {other:?}"),
            }
        }
    }
}
