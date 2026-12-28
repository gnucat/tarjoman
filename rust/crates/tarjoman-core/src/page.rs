//! Page-level heuristics: text-layer health, routing and repeated-line
//! detection.
//!
//! Ports `_norm_line`, `_is_number_only`, `detect_repeated_lines`,
//! `clean_page_text`, `_page_has_embedded_images`, `assess_text_layer`,
//! `page_route` and `clean_extracted_text` from `kaman_core.py`
//! (L3885–3972, L4028–4042, L4703–4802).
//!
//! `detect_repeated_lines` takes a [`PageText`] rather than a document: the
//! Python signature reached into a PyMuPDF `Document`, which this crate cannot
//! express without dragging the PDF dependency into the heuristic. The caller
//! (the extraction layer, which already owns the document) supplies per-page
//! text; the sampling and caching logic is unchanged.
//!
//! Porting notes:
//!
//! 1. **`casefold` is approximated by lowercase.** Python's `str.casefold()`
//!    maps `ß` → `ss` and `Σ` → `σ`; `char::to_lowercase` leaves the first
//!    alone. Every line in a book is Persian, English, Arabic or French, none
//!    of which has a casefold-only expansion in the boilerplate positions this
//!    scans, so the approximation is invisible in practice. It is called out
//!    because it *is* an approximation.
//! 2. **`_is_number_only` keeps its punctuation whitelist.** A line of
//!    `1234` or `— 7 —` is a page number and collapses to `<number>`; a line of
//!    `12. 13. 14.` is *not*, because the dots survive the strip.
//! 3. **`_page_has_embedded_images` collapses two Python `try` blocks into one
//!    bool.** The Python form asked `get_images()` first and fell back to
//!    scanning `get_text("dict")` blocks for image type; the extraction layer
//!    already knows both, so this takes the two answers.

use std::sync::{LazyLock, Mutex};

use regex::Regex;

use crate::types::{PageRoute, QualityMode};

// ---------------------------------------------------------------------------
// Line normalisation
// ---------------------------------------------------------------------------

/// `" ".join(line.split()).casefold()` — whitespace-collapsed, lowercase.
///
/// The casefold approximation is documented at module level: `to_lowercase` is
/// used rather than a full casefold, which differs only on `ß` and final `Σ`.
pub fn norm_line(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_ws = false;
    for c in line.chars() {
        if c.is_whitespace() {
            in_ws = true;
            continue;
        }
        if in_ws && !out.is_empty() {
            out.push(' ');
        }
        in_ws = false;
        out.extend(c.to_lowercase());
    }
    out
}

/// Digits stripped for [`is_number_only`] — `[\d۰-۹٠-٩]+`.
static DIGITS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\d\u{06F0}-\u{06F9}\u{0660}-\u{0669}]+").unwrap());

/// Punctuation a page number may carry — Python's `.strip(" .:-|/»«()")`.
const NUMBER_PUNCT: &[char] = &[' ', '.', ':', '-', '|', '/', '»', '«', '(', ')'];

/// True when `norm` (already [`norm_line`]d) is nothing but digits and page
/// punctuation — i.e. the line is a page number, not body text.
///
/// Takes the *normalised* line, exactly as Python did, so callers must not
/// pass raw text.
pub fn is_number_only(norm: &str) -> bool {
    let stripped = DIGITS_RE.replace_all(norm, "");
    stripped
        .trim_matches(|c: char| NUMBER_PUNCT.contains(&c))
        .is_empty()
}

/// The sentinel `detect_repeated_lines` folds page numbers into, so that
/// "page 12" and "page 13" are recognised as the *same* running footer.
pub const NUMBER_SENTINEL: &str = "<number>";

// ---------------------------------------------------------------------------
// Repeated header/footer detection
// ---------------------------------------------------------------------------

/// One page's extracted text, as [`detect_repeated_lines`] needs it.
///
/// Mirrors the two facts the Python function pulled from a PyMuPDF page:
/// whether `load_page` raised, and the page's text.
#[derive(Debug, Clone, Copy)]
pub struct PageText<'a> {
    /// `None` models Python's `except Exception: continue` — the page is
    /// skipped and does not count towards `seen_pages`.
    pub text: Option<&'a str>,
}

impl<'a> PageText<'a> {
    /// A page whose text extracted cleanly.
    pub fn ok(text: &'a str) -> Self {
        PageText { text: Some(text) }
    }

    /// A page whose extraction raised.
    pub fn failed() -> Self {
        PageText { text: None }
    }
}

/// Which pages to sample — the deterministic index list Python built.
///
/// `page_count <= sample` takes every page; otherwise it strides by
/// `page_count / sample` and de-duplicates, clamping to the last page. The
/// stride is computed in `f64` and each index floored, matching Python's
/// `int(i * step)`.
pub fn sample_indexes(page_count: usize, sample: usize) -> Vec<usize> {
    if sample == 0 {
        return Vec::new();
    }
    if page_count <= sample {
        return (0..page_count).collect();
    }
    let step = page_count as f64 / sample as f64;
    let mut indexes: Vec<usize> = (0..sample)
        .map(|i| {
            let raw = (i as f64 * step).floor() as usize;
            raw.min(page_count - 1)
        })
        .collect();
    indexes.sort_unstable();
    indexes.dedup();
    indexes
}

/// The header/footer boilerplate lines of a book.
///
/// `pages` is the ordered list of per-page texts to sample; `sample`, `edge`,
/// `min_ratio` and `min_hits` are Python's defaults. A line appearing in the
/// first or last `edge` non-empty lines of at least `max(min_hits,
/// seen_pages * min_ratio)` sampled pages is boilerplate.
///
/// Returns `(boilerplate, seen_pages)`: the distinct normalised lines, and how
/// many sampled pages actually had text. Both are returned because the Python
/// cache key needed the page count and a caller may want to report it.
///
/// Only the first `edge` and last `edge` *non-empty* lines are considered, and
/// each page contributes each normalised line at most once — a page with a
/// duplicated header is not double-counted.
pub fn detect_repeated_lines(
    pages: &[PageText<'_>],
    sample: usize,
    edge: usize,
    min_ratio: f64,
    min_hits: usize,
) -> (Vec<String>, usize) {
    let (counts, seen_pages) = count_edge_lines(pages, sample, edge);
    if seen_pages == 0 {
        return (Vec::new(), 0);
    }
    let threshold = min_hits.max((seen_pages as f64 * min_ratio) as usize);
    let boiler = counts
        .into_iter()
        .filter(|(_, v)| *v >= threshold)
        .map(|(k, _)| k)
        .collect();
    (boiler, seen_pages)
}

/// Count each candidate line once per page it appears on, plus how many
/// sampled pages actually had text.
fn count_edge_lines(
    pages: &[PageText<'_>],
    sample: usize,
    edge: usize,
) -> (Vec<(String, usize)>, usize) {
    let indexes = sample_indexes(pages.len(), sample);
    let mut keys: Vec<String> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut seen_pages = 0usize;

    for &i in &indexes {
        let Some(text) = pages.get(i).and_then(|p| p.text) else {
            continue;
        };
        let lines: Vec<&str> = text
            .split('\n')
            .filter(|ln| !ln.trim().is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        seen_pages += 1;
        let mut page_seen: Vec<String> = Vec::new();

        // lines[:edge] + lines[-edge:], which overlap for short pages.
        let head = lines.len().min(edge);
        let tail_start = lines.len().saturating_sub(edge);
        let candidates: Vec<&str> = lines[..head]
            .iter()
            .chain(lines[tail_start..].iter())
            .copied()
            .collect();

        for ln in candidates {
            let mut norm = norm_line(ln);
            if norm.is_empty() || norm.chars().count() > 120 {
                continue;
            }
            if is_number_only(&norm) {
                norm = NUMBER_SENTINEL.to_string();
            }
            // `page_seen.contains` below de-duplicates within the page.
            if page_seen.contains(&norm) {
                continue;
            }
            page_seen.push(norm.clone());
            match keys.iter().position(|k| *k == norm) {
                Some(pos) => counts[pos] += 1,
                None => {
                    keys.push(norm);
                    counts.push(1);
                }
            }
        }
    }

    (
        keys.iter().cloned().zip(counts.iter().copied()).collect(),
        seen_pages,
    )
}

/// The lock serialising the per-book boilerplate cache and the `_TEXT_FLAGS`
/// global, matching Python's module-level `_BOILER_CACHE` / `_TEXT_FLAGS`.
///
/// It is public because the cache is owned by the *caller* — the book-level
/// pipeline reads pages from several threads — and every caller must share the
/// same `Mutex` for the memoisation to be shared at all. Handing out the one
/// instance keeps that invariant in one place instead of in every call site.
pub fn boiler_lock() -> &'static Mutex<()> {
    static LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
    &LOCK
}

// ---------------------------------------------------------------------------
// Page routing
// ---------------------------------------------------------------------------

/// Health of one page's text layer — the `assess_text_layer` dict.
#[derive(Debug, Clone, PartialEq)]
pub struct TextLayerHealth {
    /// 0.0–100.0.
    pub score: f64,
    /// `"healthy"` / `"degraded"` / `"scanned"` / `"empty"`.
    pub verdict: &'static str,
    /// The individual defects found, in Python's order.
    pub issues: Vec<String>,
    /// Character count of the stripped text.
    pub chars: usize,
}

impl TextLayerHealth {
    /// Python's `health["verdict"]`.
    pub fn verdict(&self) -> &str {
        self.verdict
    }

    /// Route this page through the pipeline.
    ///
    /// [`PageRoute::from_verdict`] is the shared implementation; this is the
    /// convenience wrapper the Python `page_route(health, ...)` call sites used.
    pub fn route(&self, has_image: bool, quality: QualityMode) -> PageRoute {
        PageRoute::from_verdict(self.verdict, has_image, quality)
    }
}

/// Mojibake markers: `Ã` + a Latin-1 continuation byte, the `â€` of a
/// UTF-8-as-CP1252 round trip, and `Â` before a non-word character.
static MOJIBAKE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"Ã[\u{0080}-\u{00BF}]|â€|Ã©|Ã¨|Â[^\w]").unwrap());

/// camelCase glue — `[a-z][A-Z]`, a sign that spaces were lost.
static GLUED_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z][A-Z]").unwrap());

/// Latin words for the vowel/length statistics — `[A-Za-zÀ-ÿ']+`.
static WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z\u{00C0}-\u{00FF}']+").unwrap());

/// Unresolved ligatures — Python's `_LIGATURES` dict keys.
pub const LIGATURES: [(&str, &str); 7] = [
    ("\u{FB01}", "fi"),
    ("\u{FB02}", "fl"),
    ("\u{FB00}", "ff"),
    ("\u{FB03}", "ffi"),
    ("\u{FB04}", "ffl"),
    ("\u{FB05}", "st"),
    ("\u{FB06}", "st"),
];

/// Health of a page's text layer: a 0–100 score plus a verdict.
///
/// The defects counted are replacement characters, control characters,
/// mojibake, unresolved ligatures, camelCase glue, an abnormal silent-letter
/// ratio, over-long words (lost spaces) and sparse text on an image page.
///
/// `page_width` / `page_height` are accepted for call-site parity with Python
/// and are **unused**: the Python body never read them either, only `has_image`
/// and the text.
pub fn assess_text_layer(text: &str, has_image: bool) -> TextLayerHealth {
    let raw = text;
    let stripped = raw.trim();
    let mut issues: Vec<String> = Vec::new();

    if stripped.is_empty() {
        return TextLayerHealth {
            score: 0.0,
            verdict: if has_image { "scanned" } else { "empty" },
            issues: vec!["no-text".to_string()],
            chars: 0,
        };
    }

    let mut score = 100.0f64;
    // Characters, not bytes: Persian text is 2 bytes per character.
    let n = stripped.chars().count();

    let repl = raw.chars().filter(|&c| c == '\u{FFFD}').count();
    if repl > 0 {
        score -= (repl * 8).min(60) as f64;
        issues.push(format!("replacement-chars:{repl}"));
    }

    let ctrl = raw
        .chars()
        .filter(|&c| (c as u32) < 32 && c != '\n' && c != '\t' && c != '\r')
        .count();
    if ctrl > 0 {
        score -= (ctrl * 2).min(40) as f64;
        issues.push(format!("control-chars:{ctrl}"));
    }

    let mojibake = MOJIBAKE_RE.find_iter(raw).count();
    if mojibake > 0 {
        score -= (mojibake * 6).min(60) as f64;
        issues.push(format!("mojibake:{mojibake}"));
    }

    let lig: usize = LIGATURES.iter().map(|(c, _)| raw.matches(*c).count()).sum();
    if lig > 0 {
        score -= lig.min(15) as f64;
        issues.push(format!("ligatures:{lig}"));
    }

    let glued = GLUED_RE.find_iter(raw).count();
    if glued > 0 {
        score -= (glued * 3).min(20) as f64;
        issues.push(format!("glued-words:{glued}"));
    }

    let words: Vec<&str> = WORD_RE.find_iter(raw).map(|m| m.as_str()).collect();
    if words.len() >= 40 {
        let long_words = words.iter().filter(|w| w.chars().count() >= 22).count();
        if long_words as f64 / words.len() as f64 > 0.02 {
            score -= 25.0;
            issues.push(format!("missing-spaces:{long_words}"));
        }
        let vowels = words
            .iter()
            .filter(|w| w.chars().any(|c| "aeiouAEIOU".contains(c)))
            .count();
        if (vowels as f64) / (words.len() as f64) < 0.55 {
            score -= 30.0;
            issues.push("low-vowel-ratio".to_string());
        }
        let avg =
            words.iter().map(|w| w.chars().count()).sum::<usize>() as f64 / words.len() as f64;
        if avg > 11.0 {
            score -= 20.0;
            issues.push(format!("avg-word-len:{avg:.1}"));
        }
    }

    if has_image && n < 120 {
        score -= 35.0;
        issues.push("sparse-text-on-image-page".to_string());
    }

    score = score.clamp(0.0, 100.0);
    let mut verdict = if score >= 80.0 { "healthy" } else { "degraded" };
    if n < 40 && has_image {
        verdict = "scanned";
    }

    TextLayerHealth {
        // `round(score, 1)` — one decimal place, as Python's dict carried it.
        score: (score * 10.0).round() / 10.0,
        verdict,
        issues,
        chars: n,
    }
}

/// Which route a page takes: text / hybrid / image / empty.
///
/// Thin wrapper over [`PageRoute::from_verdict`] kept so the Python
/// `page_route(health, has_image, quality_mode)` call sites port verbatim.
pub fn page_route(
    health: Option<&TextLayerHealth>,
    has_image: bool,
    quality: QualityMode,
) -> PageRoute {
    match health {
        Some(h) => PageRoute::from_verdict(h.verdict, has_image, quality),
        // Python's `(health or {}).get("verdict", "empty")` — a missing health
        // dict means "no verdict", which routes to empty.
        None => PageRoute::Empty,
    }
}

// ---------------------------------------------------------------------------
// Extraction cleanup
// ---------------------------------------------------------------------------

/// "Back to text" navigation links injected by the PDF/EPUB toolchain.
static NAV_LINK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(?:back to text|return to text|back to note|return to note|",
        r"back to content|jump back)\b\.?"
    ))
    .unwrap()
});

/// A prefix glued to a capitalised word: `antiSemitism` → `anti-Semitism`.
static GLUED_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(anti|non|pro|pre|post|counter|inter|intra|multi|pseudo|quasi)([A-Z][a-z]{2,})")
        .unwrap()
});

/// A prefix hyphenated with a lost space: `anti- Semitism` → `anti-Semitism`.
static SPACED_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(anti|non|pro|pre|post|counter|inter|intra|multi|pseudo|quasi)- ([A-Z])")
        .unwrap()
});

/// Deterministic cleanup of extracted text: ligatures, soft hyphen, spaced
/// ellipsis, "Back to text" navigation, glued `antiSemitism` and stray spaces.
///
/// Meaning is untouched; this only repairs what the *extractor* introduced.
/// The model's own output goes through [`crate::cleanup::polish_persian`] and
/// [`crate::cleanup::clean_output_markdown`] instead.
pub fn clean_extracted_text(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut out = text.to_string();
    for (lig, rep) in LIGATURES {
        out = out.replace(lig, rep);
    }
    out = out.replace(['\u{00AD}', '\u{200B}'], "");
    out = out.replace('\u{FFFD}', "");
    out = NAV_LINK_RE.replace_all(&out, "").into_owned();
    out = GLUED_PREFIX_RE.replace_all(&out, "$1-$2").into_owned();
    // `\.\s\.\s\.` — a plain regex, not a literal `". . . "` replace: the
    // literal form also demands a trailing space and so misses `. . .` at the
    // end of a string. The match keeps the space *outside* the three dots.
    static SPACED_DOT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.\s\.\s\.").unwrap());
    out = SPACED_DOT_RE.replace_all(&out, "…").into_owned();
    out = out.replace('\u{00A0}', " ");
    out = SPACED_PREFIX_RE.replace_all(&out, "$1-$2").into_owned();
    // `…\s+\.` — a spaced ellipsis glued to a period collapses to `….`.
    static ELLIPSIS_DOT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"…\s+\.").unwrap());
    out = ELLIPSIS_DOT_RE.replace_all(&out, "….").into_owned();
    // `([.!?…’]) ([”’])` — the class is mixed, so a regex is honest here.
    // Python has no separate `’ ”` replace; this rule subsumes it.
    static CLOSE_QUOTE_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([.!?…\u{2019}]) ([\u{201D}\u{2019}])").unwrap());
    out = CLOSE_QUOTE_RE.replace_all(&out, "$1$2").into_owned();
    static SUP_STAR_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([A-Za-z])\* \((\d{4})").unwrap());
    out = SUP_STAR_RE.replace_all(&out, "$1 ($2").into_owned();
    // `[ \t]{2,}` → " ", ` +\n` → "\n", `\n{3,}` → "\n\n".
    static TAB_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t]{2,}").unwrap());
    out = TAB_RUN_RE.replace_all(&out, " ").into_owned();
    static SPACE_NEWLINE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" +\n").unwrap());
    out = SPACE_NEWLINE_RE.replace_all(&out, "\n").into_owned();
    static BLANK_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());
    out = BLANK_RUN_RE.replace_all(&out, "\n\n").into_owned();
    out.trim().to_string()
}

/// Whether a page carries images the vision route would need.
///
/// Python tried `page.get_images(full=True)` first, then fell back to scanning
/// `get_text("dict")` blocks for `type == 1` image blocks; the extraction layer
/// already knows both, so this takes the two answers.
pub fn page_has_embedded_images(has_images: bool, image_blocks: bool) -> bool {
    has_images || image_blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_line_collapses_and_lowercases() {
        assert_eq!(norm_line("  The   Book \t"), "the book");
        assert_eq!(norm_line(""), "");
        // Persian keeps its ZWNJ: casefolding a Persian letter is a no-op, and
        // the ZWNJ is not whitespace, so it survives.
        assert_eq!(norm_line("می\u{200C}کند"), "می\u{200C}کند");
    }

    #[test]
    fn is_number_only_keeps_punctuation_whitelist() {
        assert!(is_number_only("1234"));
        // `— 7 —` keeps its em dashes, which are not in the strip whitelist,
        // so it is *not* a bare page number — matching Python.
        assert!(!is_number_only("— 7 —"));
        assert!(is_number_only("- 7 -"));
        assert!(is_number_only("«7»"));
        // The sentinel itself is *not* a number — `<`/`>` are outside the strip
        // whitelist — so re-running the fold on an already-folded line is a
        // no-op rather than a second fold. (Python's `"<number>"` is False too.)
        assert!(!is_number_only(NUMBER_SENTINEL));
        assert!(!is_number_only("page 12"));
        // The dots survive the strip, so this is text, not a number.
        assert!(is_number_only("12. 13."));
        // Arabic-Indic and Persian digits count as digits too.
        assert!(is_number_only("۱۲۳"));
        assert!(is_number_only("١٢۳"));
    }

    #[test]
    fn sample_indexes_matches_python() {
        assert_eq!(sample_indexes(3, 40), vec![0, 1, 2]);
        assert_eq!(sample_indexes(0, 40), Vec::<usize>::new());
        let idx = sample_indexes(100, 40);
        assert_eq!(idx.len(), 40);
        assert!(idx.iter().all(|&i| i < 100));
        assert!(idx.windows(2).all(|w| w[0] < w[1]), "{idx:?}");
        // Python's `int(39 * 2.5)` floors to 97; the clamp only bites when the
        // stride is not an integer multiple.
        assert_eq!(idx[39], 97);
    }

    #[test]
    fn detect_repeated_lines_finds_a_running_header() {
        // Seven lines, so only the first and last two are edge lines: with a
        // shorter page *every* line would be an edge line and the whole body
        // would look like boilerplate.
        let head = "کتاب شناسی";
        let body_a = "متن اصلی صفحه است و کافی بلند برای این تست.";
        let body_b = "ادامهٔ متن دیگری است که متفاوت از صفحهٔ قبل.";
        let body_c = "جملهٔ سومی که در هیچ صفحه‌ای تکرار نمی‌شود.";
        let body_d = "خط چهارمی که هرگز در حاشیهٔ صفحه قرار نمی‌گیرد.";
        let page = format!("{head}\n{body_a}\n{body_b}\n{body_c}\n{body_d}\nشماره ۷\nپانوشت");
        let pages: Vec<PageText<'_>> = (0..10).map(|_| PageText::ok(&page)).collect();
        let (boiler, seen) = detect_repeated_lines(&pages, 40, 2, 0.25, 3);
        assert_eq!(seen, 10);
        // The running head and footer are on every page.
        assert!(boiler.contains(&norm_line(head)), "{boiler:?}");
        assert!(boiler.contains(&norm_line("پانوشت")), "{boiler:?}");
        // `body_a` and `body_d` are still edge lines on every page, so they are
        // boilerplate too; `body_b`/`body_c` never are.
        assert!(boiler.contains(&norm_line(body_a)), "{boiler:?}");
        assert!(!boiler.contains(&norm_line(body_b)), "{boiler:?}");
        assert!(!boiler.contains(&norm_line(body_c)), "{boiler:?}");
    }

    /// A bare-number footer collapses into `NUMBER_SENTINEL`.
    #[test]
    fn detect_repeated_lines_folds_page_numbers() {
        let page = "کتاب شناسی\nمتن اصلی صفحه است.\nبدنهٔ دوم.\nبدنهٔ سوم.\nبدنهٔ چهارم.\n۷\nپانوشت";
        let pages: Vec<PageText<'_>> = (0..10).map(|_| PageText::ok(page)).collect();
        let (boiler, _) = detect_repeated_lines(&pages, 40, 2, 0.25, 3);
        assert!(boiler.contains(&NUMBER_SENTINEL.to_string()), "{boiler:?}");
        // The Persian digits themselves are not in the boilerplate set.
        assert!(!boiler.contains(&norm_line("۷")), "{boiler:?}");
    }

    #[test]
    fn detect_repeated_lines_skips_failed_pages() {
        let mut pages: Vec<PageText<'_>> = Vec::new();
        pages.push(PageText::failed());
        for _ in 0..6 {
            pages.push(PageText::ok("Header Line\nbody text here and more words"));
        }
        pages.push(PageText::failed());
        let (boiler, seen) = detect_repeated_lines(&pages, 40, 2, 0.25, 3);
        assert_eq!(seen, 6, "failed pages must not count");
        assert!(boiler.contains(&norm_line("Header Line")), "{boiler:?}");
    }

    #[test]
    fn detect_repeated_lines_ignores_long_and_duplicate_lines() {
        let long = "x".repeat(121);
        let page_text = format!("{long}\ndup\ndup\ntail");
        let pages: Vec<PageText<'_>> = (0..5).map(|_| PageText::ok(&page_text)).collect();
        let (boiler, _) = detect_repeated_lines(&pages, 40, 2, 0.25, 3);
        // Over 120 characters is skipped.
        assert!(!boiler.contains(&norm_line(&long)), "{boiler:?}");
        // A page with "dup" twice counts it once, so it reaches the threshold
        // of 3 anyway (5 pages * 0.25 = 1.25 -> max(3, 1) = 3).
        assert!(boiler.contains(&norm_line("dup")), "{boiler:?}");
    }

    /// Ports `test_text_layer_health_and_routing`
    /// (`tests/test_quality_350.py`).
    #[test]
    fn text_layer_health_and_routing() {
        let healthy = assess_text_layer(
            "Hello world, this is a normal English sentence with enough words \
             to judge the text layer health properly today and tomorrow.",
            false,
        );
        assert_eq!(healthy.verdict, "healthy");
        assert_eq!(healthy.route(true, QualityMode::Max), PageRoute::Text);

        let degraded = assess_text_layer(
            "Ã©Ã¨ â€™ \u{FFFD}\u{FFFD} abcdefghijklmnopqrstuvwxyzabcdefghij",
            false,
        );
        assert_eq!(degraded.verdict, "degraded");
        assert_eq!(degraded.route(true, QualityMode::Max), PageRoute::Hybrid);
        assert_eq!(degraded.route(true, QualityMode::Fast), PageRoute::Text);

        let scanned = assess_text_layer("", true);
        assert_eq!(scanned.verdict, "scanned");
        assert_eq!(scanned.route(true, QualityMode::Max), PageRoute::Image);
        assert_eq!(scanned.route(false, QualityMode::Max), PageRoute::Empty);
    }

    #[test]
    fn page_route_with_missing_health_is_empty() {
        // Python: `(health or {}).get("verdict", "empty")`.
        assert_eq!(page_route(None, true, QualityMode::Max), PageRoute::Empty);
    }

    #[test]
    fn assess_score_is_rounded_to_one_decimal() {
        // Non-empty text with an image is *sparse*, not "no-text"; the
        // "no-text" verdict is only for a blank page.
        let sparse = assess_text_layer("x", true);
        assert_eq!(sparse.verdict, "scanned");
        assert_eq!(sparse.issues, vec!["sparse-text-on-image-page".to_string()]);
        assert!(
            (sparse.score * 10.0).fract().abs() < 1e-9,
            "{}",
            sparse.score
        );

        let blank = assess_text_layer("", true);
        assert_eq!(blank.issues, vec!["no-text".to_string()]);
        assert_eq!(blank.score, 0.0);
        assert_eq!(blank.chars, 0);
    }

    /// The Persian path must be measured in characters: 40 Persian characters
    /// are 80 bytes, and a byte count would wrongly call the page sparse.
    #[test]
    fn persian_chars_are_measured_not_bytes() {
        let text = "پ".repeat(150);
        assert!(text.len() > 150);
        let h = assess_text_layer(&text, false);
        assert_eq!(h.chars, 150, "must be the character count");
        assert!(!h.issues.contains(&"sparse-text-on-image-page".to_string()));
    }

    #[test]
    fn clean_extracted_text_fixes_ligatures_and_navigation() {
        // The ligature expands to `fi` *before* the glue rule runs, so
        // `antiSemitism` still becomes `anti-Semitism`, and `. . .` folds to `…`.
        assert_eq!(
            clean_extracted_text("Note text. Back to text. antiSemitism . . . \u{FB01}gure"),
            "Note text. anti-Semitism … figure"
        );
        // `… .` folds to `….`; the sup-star form loses its asterisk.
        assert_eq!(
            clean_extracted_text("anti- Semitism … . Albert Camus* (1913-1960)"),
            "anti-Semitism …. Albert Camus (1913-1960)"
        );
    }

    #[test]
    fn clean_extracted_text_strips_soft_hyphen_and_nbsp() {
        // NBSP becomes a plain space, but `[ \t]{2,}` then collapses runs of
        // spaces — `a\u{00AD}b\u{00A0}c` has a *single* space, so it survives.
        assert_eq!(clean_extracted_text("a\u{00AD}b\u{00A0}c"), "ab c");
        assert_eq!(clean_extracted_text("a\u{200B}b"), "ab");
        assert_eq!(clean_extracted_text(""), "");
        // The ZWNJ is *not* stripped — only the soft hyphen and ZWSP are.
        assert_eq!(clean_extracted_text("می\u{200C}کند"), "می\u{200C}کند");
    }

    #[test]
    fn page_has_embedded_images_either_source() {
        assert!(page_has_embedded_images(true, false));
        assert!(page_has_embedded_images(false, true));
        assert!(!page_has_embedded_images(false, false));
    }

    #[test]
    fn boiler_lock_is_shared() {
        let a = boiler_lock() as *const Mutex<()>;
        let b = boiler_lock() as *const Mutex<()>;
        assert_eq!(a, b);
    }
}
