//! Splitting recognised text into clickable words.

/// Words below this confidence are probably misread.
const UNSURE_BELOW: f32 = 75.0;

/// One recognised line, with the words found in it.
#[derive(Debug, Clone)]
pub struct Line {
    pub text: String,
    pub words: Vec<Word>,
}

#[derive(Debug, Clone)]
pub struct Word {
    pub text: String,
    /// The OCR wasn't confident, so the word may be misread.
    pub unsure: bool,
}

/// Trims punctuation and OCR noise from a token, keeping letters (including
/// å, ä, ö), digits inside words, hyphens and apostrophes inside words
/// (e.g. "linja-auto", "vaa'an").
pub fn clean_word(token: &str) -> Option<String> {
    let word = token.trim_matches(|c: char| !c.is_alphanumeric());
    let letters = word.chars().filter(|c| c.is_alphabetic()).count();
    let valid = word
        .chars()
        .all(|c| c.is_alphanumeric() || c == '-' || c == '\'' || c == '’');
    (letters >= 2 && valid).then(|| word.replace('’', "'"))
}

/// Turns OCR tokens into lines of clickable words, dropping empty lines.
pub fn to_lines(tokens: Vec<Vec<(String, f32)>>) -> Vec<Line> {
    tokens
        .iter()
        .map(|line| Line {
            text: line
                .iter()
                .map(|(t, _)| t.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            words: line
                .iter()
                .filter_map(|(t, confidence)| {
                    Some(Word {
                        text: clean_word(t)?,
                        unsure: *confidence < UNSURE_BELOW,
                    })
                })
                .collect(),
        })
        .filter(|l| !l.words.is_empty())
        .collect()
}

/// Splits typed English into tidy sentences. Unlike text on the screen, the
/// next one may start in lower case.
pub fn english_sentences(text: &str) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    words
        .split_inclusive(|w| w.ends_with(['.', '!', '?', '…']))
        .map(|sentence| tidy_english(&sentence.join(" ")))
        .collect()
}

/// Tidies a quickly typed English sentence, because the translator learned
/// from proper text: "where is my dog" → "Where is my dog?"
fn tidy_english(sentence: &str) -> String {
    const QUESTIONS: [&str; 32] = [
        "who", "whose", "what", "whats", "what's", "when", "where", "wheres", "where's", "which",
        "why", "how", "hows", "how's", "is", "are", "am", "was", "were", "do", "does", "did",
        "can", "could", "will", "would", "should", "have", "has", "may", "who's", "whos",
    ];
    let mut words: Vec<String> = sentence
        .split_whitespace()
        .map(|w| match w {
            "i" => "I".into(),
            "im" => "I'm".into(),
            "i'm" | "i'll" | "i've" | "i'd" => w.replacen('i', "I", 1),
            "dont" => "don't".into(),
            "cant" => "can't".into(),
            "lets" => "let's".into(),
            "whats" => "what's".into(),
            "wheres" => "where's".into(),
            _ => w.to_owned(),
        })
        .collect();
    // One or two words are a term such as "crafting table", not a sentence.
    if words.len() < 3 {
        return words.join(" ");
    }
    let question = QUESTIONS.contains(&words[0].to_lowercase().as_str());
    if let Some(first) = words[0].chars().next() {
        words[0] = first
            .to_uppercase()
            .chain(words[0].chars().skip(1))
            .collect();
    }
    let mut out = words.join(" ");
    if out.ends_with(char::is_alphanumeric) {
        out.push(if question { '?' } else { '.' });
    }
    out
}

/// Whether typed English should go straight to the translator. Shorter text
/// may be a phrase the dictionary knows, such as "thank you".
pub fn is_sentence(text: &str) -> bool {
    let words = text.split_whitespace().count();
    words > 3 || (words > 1 && text.trim_end().ends_with(['.', '!', '?']))
}

/// Groups screen lines into sentences for translation. A line that stops
/// mid-sentence is joined with the next one if that continues in lower case;
/// separate lines (buttons, list items) stay separate.
pub fn sentences<'a>(lines: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut blocks: Vec<String> = Vec::new();
    for line in lines {
        let line = line.trim();
        let continues = line.chars().next().is_some_and(char::is_lowercase);
        match blocks.last_mut() {
            Some(last) if continues && !last.ends_with(['.', '!', '?', '…', ':']) => {
                last.push(' ');
                last.push_str(line);
            }
            _ => blocks.push(line.to_owned()),
        }
    }

    let mut out = Vec::new();
    for block in blocks {
        let mut sentence = String::new();
        let mut words = block.split_whitespace().peekable();
        while let Some(word) = words.next() {
            if !sentence.is_empty() {
                sentence.push(' ');
            }
            sentence.push_str(word);
            let ends = word.ends_with(['.', '!', '?', '…']);
            let next_starts = words.peek().is_some_and(|w| {
                w.chars()
                    .find(|c| c.is_alphanumeric())
                    .is_some_and(char::is_uppercase)
            });
            if ends && next_starts {
                out.push(std::mem::take(&mut sentence));
            }
        }
        out.push(sentence);
    }
    // Stray symbols aren't worth translating.
    out.retain(|s| s.split_whitespace().any(|w| clean_word(w).is_some()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tidies_typed_english() {
        assert_eq!(tidy_english("where is my dog"), "Where is my dog?");
        assert_eq!(tidy_english("i  think im lost"), "I think I'm lost.");
        assert_eq!(tidy_english("Follow me now!"), "Follow me now!");
        assert_eq!(tidy_english("crafting table"), "crafting table");
        assert_eq!(
            english_sentences("who ate my food? i need wood"),
            ["Who ate my food?", "I need wood."]
        );
        assert!(is_sentence("Follow me.") && is_sentence("i want to sleep"));
        assert!(!is_sentence("how are you") && !is_sentence("home"));
    }

    #[test]
    fn cleans_punctuation_and_keeps_finnish_letters() {
        assert_eq!(clean_word("talossa,").as_deref(), Some("talossa"));
        assert_eq!(clean_word("«Hyvää").as_deref(), Some("Hyvää"));
        assert_eq!(clean_word("linja-auto.").as_deref(), Some("linja-auto"));
        assert_eq!(clean_word("vaa’an").as_deref(), Some("vaa'an"));
        assert_eq!(clean_word("—"), None);
        assert_eq!(clean_word("a"), None);
        assert_eq!(clean_word("12"), None);
        assert_eq!(clean_word("t@lo"), None);
    }

    #[test]
    fn groups_sentences() {
        // A wrapped sentence, then two sentences on one line, then buttons.
        let lines = [
            "Et voi nukkua nyt, lähistöllä",
            "on hirviöitä.",
            "Olet talossa. Kävelin noin 3.5 km!",
            "Takaisin",
            "Luo maailma",
            "--",
        ];
        assert_eq!(
            sentences(lines),
            [
                "Et voi nukkua nyt, lähistöllä on hirviöitä.",
                "Olet talossa.",
                "Kävelin noin 3.5 km!",
                "Takaisin",
                "Luo maailma",
            ]
        );
    }

    #[test]
    fn builds_lines() {
        let token = |t: &str, c| (t.to_string(), c);
        let lines = to_lines(vec![
            vec![token("Olet", 95.0), token("talossa.", 50.0)],
            vec![token("---", 90.0)],
        ]);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "Olet talossa.");
        assert_eq!(lines[0].words[1].text, "talossa");
        assert!(!lines[0].words[0].unsure && lines[0].words[1].unsure);
    }
}
