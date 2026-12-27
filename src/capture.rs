//! Screen capture (grim/slurp) and text recognition (Tesseract).
//!
//! Everything here blocks, so call it from a worker thread.

use crate::config::Config;
use image::{GrayImage, ImageFormat, RgbImage, imageops::FilterType};
use std::io::{Cursor, Write};
use std::process::{Command, Stdio};

pub type Result<T> = std::result::Result<T, String>;

/// Runs an external program and returns its stdout, turning the usual
/// failures into messages a person can act on.
fn run(program: &str, args: &[&str], stdin: Option<&[u8]>) -> Result<Vec<u8>> {
    let mut child = Command::new(program)
        .args(args)
        // Several Tesseract processes run side by side; one thread each is
        // faster than letting them compete.
        .env("OMP_THREAD_LIMIT", "1")
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => format!("`{program}` is not installed"),
            _ => format!("could not start {program}: {e}"),
        })?;

    if let (Some(data), Some(mut pipe)) = (stdin, child.stdin.take()) {
        pipe.write_all(data)
            .map_err(|e| format!("{program}: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("{program}: {e}"))?;
    if out.status.success() {
        Ok(out.stdout)
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        Err(format!("{program} failed: {err}"))
    }
}

/// Lets the user drag a rectangle with slurp. `Ok(None)` means they cancelled.
pub fn select_region() -> Result<Option<String>> {
    match run("slurp", &["-d"], None) {
        Ok(out) => {
            let geometry = String::from_utf8_lossy(&out).trim().to_string();
            Ok((!geometry.is_empty()).then_some(geometry))
        }
        // slurp exits with an error when the selection is cancelled with Esc.
        Err(e) if e.contains("selection cancelled") => Ok(None),
        Err(e) => Err(e),
    }
}

/// A monitor and where it sits in the desktop's logical coordinates.
#[derive(Debug, Clone)]
pub struct Output {
    pub name: String,
    pub x: i32,
    pub y: i32,
}

/// The monitor niri has focused (`None` on other compositors).
pub fn focused_output() -> Option<Output> {
    let out = run("niri", &["msg", "--json", "focused-output"], None).ok()?;
    let json: serde_json::Value = serde_json::from_slice(&out).ok()?;
    let coordinate = |axis| json["logical"][axis].as_i64().unwrap_or(0) as i32;
    Some(Output {
        name: json.get("name")?.as_str()?.to_owned(),
        x: coordinate("x"),
        y: coordinate("y"),
    })
}

/// Screenshot of one whole monitor (`-l 1`: fast, light compression).
pub fn screenshot_output(output: &Output) -> Result<Vec<u8>> {
    run("grim", &["-l", "1", "-o", &output.name, "-"], None)
}

/// Screenshot as PNG bytes: of `region` ("x,y wxh" from slurp) if given,
/// otherwise of the focused monitor.
pub fn screenshot(region: Option<&str>) -> Result<Vec<u8>> {
    match (region, focused_output()) {
        (Some(geometry), _) => run("grim", &["-g", geometry, "-"], None),
        (None, Some(output)) => screenshot_output(&output),
        (None, None) => run("grim", &["-"], None),
    }
}

/// Cuts a rectangle out of a screenshot. Coordinates are fractions (0–1) of
/// the image size, so they don't depend on the monitor's scale factor.
pub fn crop(png: &[u8], (x, y, w, h): (f64, f64, f64, f64)) -> Result<Vec<u8>> {
    let img = decode(png)?;
    let (iw, ih) = (img.width() as f64, img.height() as f64);
    let cut = img.crop_imm(
        (x * iw).round() as u32,
        (y * ih).round() as u32,
        ((w * iw).round() as u32).max(1),
        ((h * ih).round() as u32).max(1),
    );
    let mut out = Cursor::new(Vec::new());
    cut.write_to(&mut out, ImageFormat::Png)
        .map_err(|e| format!("could not encode image: {e}"))?;
    Ok(out.into_inner())
}

fn decode(png: &[u8]) -> Result<image::DynamicImage> {
    image::load_from_memory(png).map_err(|e| format!("bad screenshot: {e}"))
}

// ---- Image cleanup ---------------------------------------------------------
//
// Tesseract is trained on smooth, dark-on-light print and does badly on game
// text. No single cleanup suits buttons, chat over a 3D world, tooltips and
// web pages alike, so several are tried and the most confident reading wins.

/// Finds how many screen pixels make up one pixel of a game's pixel font,
/// and where that grid starts: (size, x offset, y offset).
///
/// In scaled-up pixel art every strong edge falls on a multiple of the pixel
/// size. Smooth fonts have edges everywhere, so they give `None`.
fn pixel_grid(gray: &GrayImage) -> Option<(u32, u32, u32)> {
    const STRONG: u8 = 90;
    let (w, h) = gray.dimensions();
    let mut columns = vec![0u32; w as usize];
    let mut rows = vec![0u32; h as usize];
    for y in 0..h {
        for x in 0..w {
            let p = gray.get_pixel(x, y)[0];
            if x > 0 && p.abs_diff(gray.get_pixel(x - 1, y)[0]) >= STRONG {
                columns[x as usize] += 1;
            }
            if y > 0 && p.abs_diff(gray.get_pixel(x, y - 1)[0]) >= STRONG {
                rows[y as usize] += 1;
            }
        }
    }
    let aligned = |edges: &[u32], size: u32| -> Option<u32> {
        let mut by_offset = vec![0u32; size as usize];
        for (i, n) in edges.iter().enumerate() {
            by_offset[i % size as usize] += n;
        }
        let total: u32 = by_offset.iter().sum();
        let (offset, best) = by_offset.iter().enumerate().max_by_key(|(_, n)| **n)?;
        (total >= 40 && *best as f32 >= total as f32 * 0.8).then_some(offset as u32)
    };
    (2..=8)
        .rev()
        .find_map(|size| Some((size, aligned(&columns, size)?, aligned(&rows, size)?)))
}

/// Shrinks scaled-up pixel art back to one image pixel per font pixel.
fn to_native(img: &RgbImage, (size, ox, oy): (u32, u32, u32)) -> RgbImage {
    let (w, h) = ((img.width() - ox) / size, (img.height() - oy) / size);
    RgbImage::from_fn(w.max(1), h.max(1), |x, y| {
        *img.get_pixel(
            (ox + x * size + size / 2).min(img.width() - 1),
            (oy + y * size + size / 2).min(img.height() - 1),
        )
    })
}

/// Black-on-white pictures of the same text, cleaned up in different ways.
fn candidates(img: &RgbImage, scale: u32) -> Vec<GrayImage> {
    let gray = image::imageops::grayscale(img);
    let grid = pixel_grid(&gray);
    let img = match grid {
        Some(grid) => &to_native(img, grid),
        None => img,
    };
    let gray = image::imageops::grayscale(img);
    // Brightest channel, so coloured text counts as bright too.
    let value = GrayImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y);
        image::Luma([p[0].max(p[1]).max(p[2])])
    });
    let range = |g: &GrayImage| {
        let (lo, hi) = g.iter().fold((255, 0), |(l, h), &p| (p.min(l), p.max(h)));
        (lo as f32, (hi as f32).max(lo as f32 + 1.0))
    };
    let map = |g: &GrayImage, f: &dyn Fn(f32) -> f32| {
        let mut out = g.clone();
        out.iter_mut()
            .for_each(|p| *p = f(*p as f32).clamp(0.0, 255.0) as u8);
        out
    };

    let (lo, hi) = range(&gray);
    let stretch = move |p: f32| (p - lo) * 255.0 / (hi - lo);
    let mut out = vec![map(&gray, &stretch), map(&gray, &|p| 255.0 - stretch(p))];

    // Keep only the brightest (or darkest) pixels: this removes text shadows
    // and busy backgrounds.
    let (_, brightest) = range(&value);
    for keep in [0.95, 0.8, 0.6] {
        out.push(map(&value, &|p| {
            if p >= brightest * keep { 0.0 } else { 255.0 }
        }));
    }
    if grid.is_some() {
        let limit = lo + (hi - lo) * 0.35;
        out.push(map(&gray, &|p| if p <= limit { 0.0 } else { 255.0 }));
    }

    out.iter()
        .map(|g| {
            let big = image::imageops::resize(
                g,
                g.width() * scale,
                g.height() * scale,
                FilterType::CatmullRom,
            );
            // Tesseract misses text that touches the edge, so add a margin
            // in the background colour (the median).
            let mut sorted = big.as_raw().clone();
            let middle = sorted.len() / 2;
            let background = *sorted.select_nth_unstable(middle).1;
            let mut framed = GrayImage::from_pixel(
                big.width() + 40,
                big.height() + 40,
                image::Luma([background]),
            );
            image::imageops::replace(&mut framed, &big, 20, 20);
            framed
        })
        .collect()
}

// ---- Recognition -------------------------------------------------------------

/// A recognised token and Tesseract's confidence in it (0–100).
pub type Token = (String, f32);

/// Reads Tesseract's TSV output into lines of tokens.
fn parse_tsv(tsv: &str) -> Vec<Vec<Token>> {
    let mut lines: Vec<Vec<Token>> = Vec::new();
    let mut current = None;
    for row in tsv.lines().skip(1) {
        let cols: Vec<&str> = row.split('\t').collect();
        // Level 5 rows are words; columns 2–4 are block, paragraph and line.
        if cols.len() != 12 || cols[0] != "5" || cols[11].trim().is_empty() {
            continue;
        }
        let line = (cols[2].to_owned(), cols[3].to_owned(), cols[4].to_owned());
        if current.as_ref() != Some(&line) {
            lines.push(Vec::new());
            current = Some(line);
        }
        let confidence = cols[10].parse().unwrap_or(0.0);
        lines
            .last_mut()
            .unwrap()
            .push((cols[11].trim().to_owned(), confidence));
    }
    lines
}

/// How believable a reading is: rewards long, confident words and punishes
/// the stray symbols that noisy backgrounds produce.
fn plausibility(lines: &[Vec<Token>]) -> f32 {
    lines
        .iter()
        .flatten()
        .map(|(text, confidence)| match crate::text::clean_word(text) {
            Some(word) => (confidence - 40.0).max(0.0) * word.chars().count() as f32,
            None => -30.0,
        })
        .sum()
}

/// Recognises the text in a PNG screenshot, as lines of tokens.
pub fn ocr(png: &[u8], config: &Config) -> Result<Vec<Vec<Token>>> {
    let img = decode(png)?.to_rgb8();
    let images = candidates(&img, config.ocr_scale.clamp(1, 6));
    let readings: Vec<Result<Vec<Vec<Token>>>> = std::thread::scope(|scope| {
        let jobs: Vec<_> = images
            .iter()
            .map(|image| scope.spawn(move || recognise(image, config)))
            .collect();
        jobs.into_iter()
            .map(|j| {
                j.join()
                    .unwrap_or_else(|_| Err("OCR thread crashed".into()))
            })
            .collect()
    });

    let mut best: Option<(f32, Vec<Vec<Token>>)> = None;
    let mut error = None;
    for reading in readings {
        match reading {
            Ok(lines) => {
                let score = plausibility(&lines);
                if best.as_ref().is_none_or(|(s, _)| score > *s) {
                    best = Some((score, lines));
                }
            }
            Err(e) => error = Some(e),
        }
    }
    let Some((_, mut lines)) = best else {
        return Err(error.unwrap_or_else(|| "OCR gave no result".into()));
    };
    // Very low confidence means it wasn't text at all.
    for line in &mut lines {
        line.retain(|(_, confidence)| *confidence >= 25.0);
    }
    lines.retain(|line| !line.is_empty());
    Ok(lines)
}

fn recognise(image: &GrayImage, config: &Config) -> Result<Vec<Vec<Token>>> {
    let mut png = Cursor::new(Vec::new());
    image
        .write_to(&mut png, ImageFormat::Png)
        .map_err(|e| format!("could not encode image: {e}"))?;
    let psm = config.ocr_psm.to_string();
    let out = run(
        "tesseract",
        &[
            "stdin",
            "stdout",
            "-l",
            &config.ocr_lang,
            "--psm",
            &psm,
            "tsv",
        ],
        Some(png.get_ref()),
    )
    .map_err(|e| {
        if e.contains("Failed loading language") {
            format!(
                "Tesseract has no '{}' language data (install tesseract-data-fin)",
                config.ocr_lang
            )
        } else {
            e
        }
    })?;
    Ok(parse_tsv(&String::from_utf8_lossy(&out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_pixel_grid_only_in_pixel_art() {
        // A 4x enlarged checkerboard, cropped 3 pixels in: the grid starts at 1.
        let art = GrayImage::from_fn(200, 200, |x, y| {
            image::Luma([if ((x + 3) / 4 + (y + 3) / 4) % 2 == 0 {
                255
            } else {
                0
            }])
        });
        assert_eq!(pixel_grid(&art), Some((4, 1, 1)));
        let detailed = GrayImage::from_fn(200, 200, |x, y| {
            image::Luma([if (x + y) % 2 == 0 { 255 } else { 0 }])
        });
        assert_eq!(pixel_grid(&detailed), None);
    }

    #[test]
    fn groups_words_into_lines() {
        let tsv = "header\n\
            5\t1\t1\t1\t1\t1\t0\t0\t9\t9\t96.5\tLuo\n\
            5\t1\t1\t1\t1\t2\t0\t0\t9\t9\t90\tmaailma\n\
            5\t1\t1\t1\t2\t1\t0\t0\t9\t9\t80\tTakaisin\n";
        let lines = parse_tsv(tsv);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0][1], ("maailma".to_string(), 90.0));
    }

    /// Reads image files and prints one JSON line each:
    /// `OCR_IMAGES="a.png b.png" cargo test ocr_images -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn ocr_images() {
        for path in std::env::var("OCR_IMAGES")
            .expect("set OCR_IMAGES")
            .split_whitespace()
        {
            let png = std::fs::read(path).unwrap();
            let lines = ocr(&png, &Config::default()).unwrap();
            println!("{}", serde_json::json!({ "path": path, "lines": lines }));
        }
    }
}
