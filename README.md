# finnish-overlay

Learn Finnish from whatever is on your screen: Minecraft, a browser, any game.

1. Press a key: the screen freezes and dims. Drag a box over some Finnish text
   (Enter reuses the previous box, Esc or right-click cancels).
2. The overlay reads it (OCR) and shows each word as a button. A dotted
   underline marks words that were hard to read and may be wrong.
3. Click a word: you get its base form (*talossa* → *talo*), grammar
   (*inessive singular*), IPA, meanings and examples from Wiktionary.
4. **▶ Kuuntele** plays a native recording if Wiktionary has one, otherwise
   an offline neural Finnish voice ([Piper](https://huggingface.co/rhasspy/piper-voices)'s
   "Harri", 63 MB, downloaded on first use).
5. **＋ Anki** adds a card: the word on the front; its translation,
   pronunciation, dictionary meanings and the translated example sentence on
   the back. Words that already have a card are marked green.

**English → Suomi** is the tab for the other direction: type an English word
(*home*) and you get the Finnish words for each of its meanings (*koti*,
*kotimaa*, *kotiin*…). Click one for the same details, sound and Anki card.
Type a whole sentence and you get it in Finnish, with its words to click. That
uses the larger
[OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-fi) model
(Helsinki-NLP, CC-BY 4.0), also offline: a 470 MB download on first use, 360 MB
on disk afterwards. It is a machine translation, so it can be wrong.

**Käännä · Translate** translates the whole text into English. You can also
type a sentence into the search box. This runs offline with the
[OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-fi-en) model
(Helsinki-NLP, Apache-2.0), downloaded on first use (110 MB) to
`~/.local/share/finnish-overlay/`. Anki cards are translated
with it too.

## Install

System packages (Arch / CachyOS):

```sh
sudo pacman -S gtk4-layer-shell tesseract tesseract-data-fin tesseract-data-eng grim slurp espeak-ng anki mpv
```

Build and install the binary to `~/.cargo/bin`:

```sh
cargo install --path .
```

### Anki

Open Anki and install the **AnkiConnect** add-on
(Tools → Add-ons → Get Add-ons → code `2055492159`), then restart Anki.
Anki must be open when you add cards. On first use the app creates the deck
**Suomi** and the note type **Suomi Overlay**.

## Key bindings (niri)

Add to `~/.config/niri/config.kdl`, inside `binds { … }`:

```kdl
Mod+Alt+S { spawn "finnish-overlay" "select"; }   // pick an area and read it
Mod+Alt+F { spawn "finnish-overlay" "capture"; }  // read the same area again
Mod+Alt+D { spawn "finnish-overlay" "toggle"; }   // show / hide the panel
Mod+Alt+E { spawn "finnish-overlay" "english"; }  // type an English word
```

The first command starts the overlay in the background. After that every
command goes to the running instance.

**Tip for games:** use `select` once on the chat or subtitle area, then just
press `capture` whenever new text appears. In Minecraft, press Esc first to
free the mouse so you can click words.

Drag the panel by its top bar; the position is remembered in
`~/.local/state/finnish-overlay/position`. Clicks outside the panel go to the
app underneath.

## Commands

```
finnish-overlay [show|select|capture|screen|lookup WORD|english [TEXT]|translate [TEXT]|toggle|hide|quit]
```

## Settings

Optional `~/.config/finnish-overlay/config.toml`:

```toml
ocr_lang = "fin"        # "fin+eng" for mixed text
ocr_psm = 6             # 6 = block of text, 11 = scattered text (full screens)
ocr_scale = 3           # enlargement before OCR (game pixel fonts are detected)
anki_deck = "Suomi"
anki_model = "Suomi Overlay"
anki_url = "http://127.0.0.1:8765"
neural_voice = true     # false = robotic espeak-ng voice, no download
tts_voice = "fi"        # espeak-ng voice, used as the fallback
```

Lookups are cached in `~/.cache/finnish-overlay/`.

## Development

```sh
cargo run -- show                          # run from source
cargo test                                 # offline tests
cargo test -- --ignored --nocapture        # live Wiktionary tests
cargo run --no-default-features            # normal window instead of overlay
```
