//! Guesses the dictionary form of an inflected Finnish word by undoing its
//! endings. Wiktionary has pages for many inflected forms, but not for all:
//! *ruokani* ("my food") and *timantteja* ("diamonds") are missing.
//!
//! These are only guesses, best first; the caller checks which ones exist.

/// More would not fit in one question to Wiktionary.
const MOST: usize = 50;

pub fn base_forms(word: &str) -> Vec<String> {
    let word = word.to_lowercase();
    if word.chars().count() < 4 {
        return Vec::new();
    }
    let mut found = Guesses {
        original: word.clone(),
        list: Vec::new(),
    };

    // Whole words under -kin, -ko and so on, and possessive endings: what is
    // left is often a word with a page of its own (talossani → talossa).
    let mut words = vec![word.clone()];
    for clitic in ["kin", "kaan", "kään", "han", "hän", "ko", "kö", "pa", "pä"] {
        if let Some(rest) = word.strip_suffix(clitic) {
            words.push(rest.to_owned());
        }
    }
    for i in 0..words.len() {
        let word = words[i].clone();
        for ending in ["ni", "si", "mme", "nne", "nsa", "nsä"] {
            if let Some(rest) = word.strip_suffix(ending) {
                words.push(rest.to_owned());
                // taloksemme → taloksi
                if let Some(stem) = rest.strip_suffix("kse") {
                    words.push(format!("{stem}ksi"));
                }
            }
        }
        // talossaan → talossa
        for case in [
            "ssa", "sta", "lla", "lta", "ssä", "stä", "llä", "ltä", "lle",
        ] {
            let vowel = &case[2..];
            if word.ends_with(&format!("{case}{vowel}n")) {
                words.push(word[..word.len() - vowel.len() - 1].to_owned());
            }
        }
    }
    for word in &words {
        found.add(word.clone());
    }
    for word in &words {
        undo_case(word, &mut found);
    }
    for word in &words {
        undo_person(word, &mut found);
    }
    found.list.truncate(MOST);
    found.list
}

struct Guesses {
    original: String,
    list: Vec<String>,
}

impl Guesses {
    fn add(&mut self, guess: String) {
        // Very short leftovers match unrelated words.
        let letters = guess.chars().count();
        let enough = letters >= 3 && letters * 5 >= self.original.chars().count() * 2;
        if enough && guess != self.original && !self.list.contains(&guess) {
            self.list.push(guess);
        }
    }
}

const PLURALS: [&str; 14] = [
    "ihin", "itten", "issa", "issä", "iden", "ita", "itä", "ien", "jen", "ja", "jä", "ia", "iä",
    "siin",
];
const CASES: [&str; 19] = [
    "ssa", "ssä", "sta", "stä", "lla", "llä", "lta", "ltä", "lle", "ksi", "tta", "ttä", "na", "nä",
    "ta", "tä", "seen", "n", "t",
];

/// The last part of a compound word that may have a page of its own, with
/// the first part kept in front: "päävalikkoon" → ("pää", ["valikkoon",
/// "valikko"…]). The longest tails come first.
pub fn compound_tails(word: &str) -> Vec<(String, Vec<String>)> {
    let word = word.to_lowercase();
    let starts: Vec<usize> = word.char_indices().map(|(i, _)| i).collect();
    let mut out = Vec::new();
    // Both parts need a few letters and a vowel.
    for &at in starts.iter().skip(3).take(starts.len().saturating_sub(6)) {
        let (head, tail) = word.split_at(at);
        if head.contains(is_vowel) && tail.contains(is_vowel) {
            let mut tails = base_forms(tail);
            tails.insert(0, tail.to_owned());
            out.push((head.to_owned(), tails));
        }
    }
    out
}

/// Nouns and adjectives.
fn undo_case(word: &str, found: &mut Guesses) {
    // taloon → talo, maahan → maa
    let letters: Vec<char> = word.chars().collect();
    if let [rest @ .., a, b, 'n'] = letters.as_slice()
        && is_vowel(*b)
    {
        if a == b {
            from_singular(&rest.iter().chain([a]).collect::<String>(), found);
        } else if *a == 'h' {
            from_singular(&rest.iter().collect::<String>(), found);
        }
    }
    for ending in PLURALS {
        if let Some(stem) = word.strip_suffix(ending) {
            from_plural(stem, found);
        }
    }
    for ending in CASES {
        if let Some(stem) = word.strip_suffix(ending) {
            if let Some(stem) = stem.strip_suffix('i') {
                from_plural(stem, found);
            }
            from_singular(stem, found);
        }
    }
    if let Some(stem) = word.strip_suffix(['a', 'ä']) {
        from_singular(stem, found);
    }
}

/// `stem` is what precedes a singular ending: "kive" → "kivi".
fn from_singular(stem: &str, found: &mut Guesses) {
    for (ending, base) in [
        ("kse", "s"),
        ("se", "nen"),
        ("ude", "us"),
        ("yde", "ys"),
        ("de", "si"),
        ("ime", "in"),
        ("is", "inen"),
    ] {
        if let Some(start) = stem.strip_suffix(ending) {
            for start in strong(&format!("{start}{base}"), base.len()) {
                found.add(start);
            }
        }
    }
    // These go the other way: kankaa- → kangas, satee- → sade.
    for (ending, base) in [("ee", "e"), ("aa", "as"), ("ää", "äs"), ("ii", "is")] {
        if let Some(start) = stem.strip_suffix(ending) {
            found.add(format!("{start}{base}"));
            for (full, weak) in GRADES {
                if let Some(start) = start.strip_suffix(full) {
                    found.add(format!("{start}{weak}{base}"));
                }
            }
        }
    }
    for stem in strong(stem, 0) {
        if let Some(start) = stem.strip_suffix('e') {
            found.add(format!("{start}i"));
        }
        found.add(stem);
    }
}

/// `stem` is what precedes the plural -i- or -j-: "timantte" → "timantti".
fn from_plural(stem: &str, found: &mut Guesses) {
    let a = if is_front(&found.original) { 'ä' } else { 'a' };
    if let Some(start) = stem.strip_suffix("ks") {
        found.add(format!("{start}s"));
    }
    if let Some(start) = stem.strip_suffix('s') {
        found.add(format!("{start}nen"));
    }
    if stem.ends_with(is_vowel) {
        for stem in strong(stem, 0) {
            let start = &stem[..stem.len() - stem.chars().last().map_or(0, char::len_utf8)];
            match stem.chars().last() {
                Some('e') => {
                    found.add(format!("{start}i"));
                    found.add(stem.clone());
                }
                Some('o' | 'ö') => {
                    found.add(stem.clone());
                    found.add(format!("{start}{a}"));
                }
                _ => found.add(stem.clone()),
            }
        }
    } else {
        for end in [a, 'i', 'e'] {
            for guess in strong(&format!("{stem}{end}"), 0) {
                found.add(guess);
            }
        }
    }
}

/// Verbs: "tarvitsisin" and "tarvitsemme" → "tarvita".
fn undo_person(word: &str, found: &mut Guesses) {
    let a = if is_front(word) { 'ä' } else { 'a' };
    let mut stems = Vec::new();
    for ending in ["mme", "tte", "vat", "vät", "n", "t", ""] {
        if let Some(stem) = word.strip_suffix(ending) {
            for mood in ["isi", "i"] {
                if let Some(stem) = stem.strip_suffix(mood) {
                    stems.push(stem.to_owned());
                }
            }
            if !ending.is_empty() {
                stems.push(stem.to_owned());
            }
        }
    }
    for stem in &stems {
        if let Some(start) = stem.strip_suffix("itse").or(stem.strip_suffix("its")) {
            found.add(format!("{start}it{a}"));
        }
        if let Some(start) = stem.strip_suffix(['a', 'ä']) {
            found.add(format!("{start}t{a}"));
        }
        for stem in strong(stem, 0) {
            found.add(format!("{stem}{a}"));
        }
        found.add(format!("{stem}d{a}"));
    }
}

/// Consonants that alternate inside words, as (strong, weak).
const GRADES: [(&str, &str); 13] = [
    ("nt", "nn"),
    ("mp", "mm"),
    ("nk", "ng"),
    ("lt", "ll"),
    ("rt", "rr"),
    ("kk", "k"),
    ("pp", "p"),
    ("tt", "t"),
    ("t", "d"),
    ("p", "v"),
    ("lk", "l"),
    ("rk", "r"),
    ("hk", "h"),
];

/// The word itself and with the consonant before its last vowels in the
/// strong grade: "kadu" → "katu", "hakki" stays, "kaupa" → "kauppa".
/// `skip` bytes at the end belong to a suffix.
fn strong(word: &str, skip: usize) -> Vec<String> {
    let mut out = vec![word.to_owned()];
    let (body, suffix) = word.split_at(word.len() - skip);
    let start = body.trim_end_matches(is_vowel);
    let suffix = format!("{}{suffix}", &body[start.len()..]);
    for (full, weak) in GRADES {
        if let Some(start) = start.strip_suffix(weak)
            && !(weak.len() == 1 && start.ends_with(weak))
        {
            out.push(format!("{start}{full}{suffix}"));
        }
    }
    out
}

fn is_vowel(c: char) -> bool {
    "aeiouyäöå".contains(c)
}

/// Whether endings take ä rather than a.
fn is_front(word: &str) -> bool {
    !word.contains(['a', 'o', 'u'])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undoes_endings() {
        for (form, base) in [
            ("ruokani", "ruoka"),
            ("tavarani", "tavara"),
            ("talossani", "talossa"),
            ("talossaan", "talossa"),
            ("timantteja", "timantti"),
            ("auringonlaskua", "auringonlasku"),
            ("kadulla", "katu"),
            ("kysymyksen", "kysymys"),
            ("punaisia", "punainen"),
            ("kivistä", "kivi"),
            ("koirien", "koira"),
            ("taloonkin", "taloon"),
            ("kylään", "kylä"),
            ("tarvitsisin", "tarvita"),
            ("kankaat", "kangas"),
            ("sateessa", "sade"),
            ("kyläläistä", "kyläläinen"),
        ] {
            let guesses = base_forms(form);
            assert!(guesses.iter().any(|g| g == base), "{form}: {guesses:?}");
        }
        assert!(base_forms("on").is_empty());
        let tails = compound_tails("päävalikkoon");
        assert!(
            tails
                .iter()
                .any(|(head, t)| head == "pää" && t.iter().any(|g| g == "valikko"))
        );
    }
}
