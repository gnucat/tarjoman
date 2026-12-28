//! Output-format cleanup and the Persian orthography repair pass.
//!
//! Ports `_strip_inline_markdown`, `_marker`, `_footnote_line`,
//! `clean_output_markdown`, `isolate_latin_runs` (L2172–2450),
//! `polish_persian` plus its stem/compound tables (L1885–2154), and
//! `response_to_output` / `_as_text` / `assemble_output` /
//! `response_text` / `finish_reason_name` (L2453–2534) from
//! `kaman_core.py`, together with `build_review_prompt` (the
//! `build_qc_prompt` alias at L1685).
//!
//! The last group is here rather than in a module of its own because it is the
//! other half of the same pipeline: [`assemble_output`] turns the model's JSON
//! into the text template that [`clean_output_markdown`] then renders, and
//! [`response_to_output`] is the single entry point that decides which of the
//! two post-passes a reply gets.
//!
//! These are the two deterministic post-passes between the model and the user.
//! `clean_output_markdown` converts raw Markdown into the final text template
//! and moves footnotes to the page end; `polish_persian` repairs the
//! orthographic defects a model produces regardless of engine. Neither changes
//! meaning.
//!
//! Four porting notes that shaped the implementation:
//!
//! 1. **`regex` has no look-around, so Python's `(?<![\w‌])` / `(?![\w‌])`
//!    guards are hand-rolled.** [`replace_guarded`] and [`replace_first_guarded`]
//!    run the pattern over the whole string and then *validate the boundary
//!    characters* in Rust, which is the same semantics with one pass. The guard
//!    character class is `\w` or ZWNJ — so a ZWNJ already present blocks a
//!    re-insertion, which is what makes the whole pass idempotent.
//! 2. **The ZWNJ (U+200C), the FSI (U+2068) and the PDI (U+2069) isolates must
//!    survive every transform.** [`tests`] assert it at each stage; the isolates
//!    in particular are inserted by [`isolate_latin_runs`] and then never
//!    touched again, because a second pass would nest them.
//! 3. **Counts are `.chars().count()`, never byte length.** The `.{2,70}`
//!    heading-length bound and the `len(draft) // 2` acceptance gates in
//!    [`crate::qc`] are all character counts.
//! 4. **Python's `\w` is Unicode-aware and so is `regex`'s**, but `char::is_alphabetic`
//!    is broader still (it accepts ZWNJ-adjacent marks). [`is_word_char`] uses
//!    `is_alphabetic() || is_numeric()`, which matches the cases that matter
//!    here; the difference shows only on combining marks.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::directions;
use crate::error::{Error, Result};
use crate::i18n::msg;
use crate::jsonutil::{extract_body_text, parse_json_response};
use crate::verify::{persian_to_ascii_digits, to_persian_digits};

// ---------------------------------------------------------------------------
// Isolate constants
// ---------------------------------------------------------------------------

/// FIRST STRONG ISOLATE (U+2068) — Python's `_FSI`.
pub const FSI: char = '\u{2068}';

/// POP DIRECTIONAL ISOLATE (U+2069) — Python's `_PDI`.
pub const PDI: char = '\u{2069}';

/// ZERO WIDTH NON-JOINER (U+200C) — Python's `_ZWNJ`, the Persian half-space.
pub const ZWNJ: char = '\u{200C}';

/// SOFT HYPHEN (U+00AD), which `polish_persian` removes.
pub const SOFT_HYPHEN: char = '\u{00AD}';

/// ZERO WIDTH JOINER (U+200D), which `polish_persian` removes.
pub const ZWJ: char = '\u{200D}';

/// ZERO WIDTH SPACE (U+200B), which `polish_persian` removes.
pub const ZWSP: char = '\u{200B}';

/// True for a character in the Arabic block U+0600–U+06FF — Python's
/// `[؀-ۿ]`, which the whole Persian-target branch keys off.
fn is_arabic_char(c: char) -> bool {
    ('\u{0600}'..='\u{06FF}').contains(&c)
}

/// Python's `\w` as a `regex` character class: `str.isalnum() or c == '_'`.
///
/// This is *not* `regex`'s own `\w`. The two differ on exactly one class of
/// character that matters here: U+200C (ZWNJ) is `Cf`, so Python does not
/// treat it as a word character, while `regex`'s `\w` does. That difference is
/// load-bearing. A greedy `\w{2,}` in `regex` swallows an existing ZWNJ, so the
/// `ها`/`ترین`/`شناس` suffix rules would re-insert a half-space next to one
/// already present and turn `کتاب\u{200c}ها` into `کتاب\u{200c}\u{200c}ها`.
/// Excluding `Cf` (via the positive `Alphabetic|M|N|Pc` set) makes the class
/// behave like Python's for every character the tables actually see: Latin,
/// Arabic/Persian letters, ASCII and Arabic-Indic digits, and `_`.
///
/// `pub(crate)` so `_regexprobe` can assert the difference from `regex`'s own
/// `\w` directly — see [`crate::_regexprobe::regex_w_is_not_python_w`].
pub(crate) const WORD: &str = r"[\p{Alphabetic}\p{M}\p{N}\p{Pc}]";

/// True for a character Python's `\w` would match: a letter, a digit or an
/// underscore. Underscore is included because `str.isalnum()` alone would miss
/// it, and `_` does appear in extracted Markdown.
///
/// Note this is the *char-wise* twin of [`WORD`] and agrees with it on the
/// ZWNJ: `is_alphanumeric()` is false for `Cf`.
pub(crate) fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Python's `[؀-ۿA-Za-z]` — the "has real content" test used before treating a
/// footnote line as a footnote.
fn has_word_content(s: &str) -> bool {
    s.chars()
        .any(|c| is_arabic_char(c) || c.is_ascii_alphabetic())
}

// ---------------------------------------------------------------------------
// Guarded replacement (the look-around seam)
// ---------------------------------------------------------------------------

/// Apply `re` over `text`, keeping only matches whose character before and
/// after the match satisfies `guard`.
///
/// This is `re.sub(pattern, repl, text)` where the pattern is wrapped in
/// `(?<![\w‌])…(?![\w‌])`. Because `regex` cannot express that look-around, the
/// pattern is matched greedily over the whole string and each match is then
/// rejected or accepted here — the same result, and a single pass over the text.
///
/// `repl` receives the captures (so `&m[1]`, `&m[0]` and named groups all work)
/// and returns the replacement.
///
/// Iterating [`Regex::captures_iter`] rather than `find_iter` is what makes the
/// captures available: `regex` exposes no way to build a `Captures` from a
/// bare `Match`, and the offsets come from [`Captures::get_match`].
pub fn replace_guarded<F>(
    text: &str,
    re: &Regex,
    mut guard: impl FnMut(usize, usize) -> bool,
    mut repl: F,
) -> String
where
    F: FnMut(&regex::Captures<'_>) -> String,
{
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for caps in re.captures_iter(text) {
        let m = caps.get_match();
        if !guard(m.start(), m.end()) {
            continue;
        }
        out.push_str(&text[last..m.start()]);
        out.push_str(&repl(&caps));
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

// ---------------------------------------------------------------------------
// Inline Markdown
// ---------------------------------------------------------------------------

/// Raw footnote marker `[^94]`.
static FOOTNOTE_MARKER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[\^(\d{1,3})\]").unwrap());

/// A run of superscript digits (¹²³ …).
static SUPERSCRIPT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+").unwrap());

/// A Markdown image `![alt](url)`.
static IMAGE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"!\[([^\]]*)\]\(([^)\s]+)\)").unwrap());

/// A Markdown link `[text](url)`.
static LINK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[([^\]]+)\]\(([^)\s]+)\)").unwrap());

/// Inline code `` `x` ``.
static INLINE_CODE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"`([^`\n]+)`").unwrap());

/// Backslash escapes of a Markdown punctuation character.
static BACKSLASH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\([\\`*_{}\[\]()#+\-.!>])").unwrap());

/// Superscript digits → ASCII, Python's `_super` translate table.
fn super_to_ascii(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '⁰' => '0',
            '¹' => '1',
            '²' => '2',
            '³' => '3',
            '⁴' => '4',
            '⁵' => '5',
            '⁶' => '6',
            '⁷' => '7',
            '⁸' => '8',
            '⁹' => '9',
            _ => c,
        })
        .collect()
}

/// Convert inline Markdown to the final text template.
///
/// Footnote markers and superscripts become plain numbers (Persian digits when
/// `quote_latin_titles`, i.e. when the target is Persian), images and links
/// collapse to their text, code spans lose their backticks, and the six
/// emphasis forms are unwrapped. A leftover `*` is dropped.
///
/// When `quote_latin_titles` is set and an emphasis run contains Latin letters
/// but no Arabic-block characters, it is wrapped in guillemets `«»` instead —
/// a Latin title in Persian text needs the delimiter to read as a title.
pub fn strip_inline_markdown(text: &str, quote_latin_titles: bool) -> String {
    let mut out = text.to_string();

    // 3.6.0: a raw `[^94]` or a superscript must not survive into the final text.
    out = FOOTNOTE_MARKER_RE
        .replace_all(&out, |m: &regex::Captures<'_>| {
            let digits = &m[1];
            if quote_latin_titles {
                to_persian_digits(digits)
            } else {
                digits.to_string()
            }
        })
        .into_owned();
    out = SUPERSCRIPT_RE
        .replace_all(&out, |m: &regex::Captures<'_>| {
            format!("[{}]", super_to_ascii(&m[0]))
        })
        .into_owned();

    // Image, then link: the text stays, the URL is appended only when it differs.
    out = IMAGE_RE
        .replace_all(&out, |m: &regex::Captures<'_>| {
            let alt = &m[1];
            let url = &m[2];
            if alt.is_empty() {
                url.to_string()
            } else {
                alt.to_string()
            }
        })
        .into_owned();
    out = LINK_RE
        .replace_all(&out, |m: &regex::Captures<'_>| {
            let label = &m[1];
            let url = &m[2];
            if label == url {
                label.to_string()
            } else {
                format!("{label} ({url})")
            }
        })
        .into_owned();

    out = INLINE_CODE_RE.replace_all(&out, "$1").into_owned();

    // Emphasis: ***x*** / **x** / *x* / ___x___ / __x__ / _x_. The last form is
    // guarded on both sides by a non-word character, so snake_case survives.
    let emphasis: [(&str, bool); 6] = [
        (r"\*\*\*([^*\n]+)\*\*\*", false),
        (r"\*\*([^*\n]+)\*\*", false),
        (r"\*([^*\n]+)\*", false),
        (r"___([^_\n]+)___", false),
        (r"__([^_\n]+)__", false),
        (r"_([^_\n]+)_", true),
    ];
    for (pattern, guarded) in emphasis {
        let re = Regex::new(pattern).expect("valid emphasis pattern");
        out = if guarded {
            let snapshot = out.clone();
            replace_guarded(
                &snapshot,
                &re,
                |s, e| guard_at(&snapshot, s, e),
                |m| emphasis_repl(m, quote_latin_titles),
            )
        } else {
            re.replace_all(&out, |m: &regex::Captures<'_>| {
                emphasis_repl(m, quote_latin_titles)
            })
            .into_owned()
        };
    }

    // A lone star (an unpaired superscript or footnote) never survives.
    out = out.replace('*', "");
    out = BACKSLASH_RE.replace_all(&out, "$1").into_owned();
    out
}

/// One emphasis group: unwrap it, quoting a Latin-only title when asked.
fn emphasis_repl(m: &regex::Captures<'_>, quote_latin_titles: bool) -> String {
    let inner = m[1].trim();
    if quote_latin_titles
        && inner.chars().any(|c| c.is_ascii_alphabetic())
        && !inner.chars().any(is_arabic_char)
    {
        format!("«{inner}»")
    } else {
        inner.to_string()
    }
}

// ---------------------------------------------------------------------------
// Footnote lines
// ---------------------------------------------------------------------------

/// A footnote definition — `(marker, text)`, or `None` when the line is not a
/// footnote.
///
/// The four shapes seen in real output, all accepting Latin or Persian digits:
///
/// - `[^2]: text`
/// - `2. text` / `۲) text` — but only from marker 10 up, and only when the text
///   has real content, so a numbered list is not mistaken for a footnote;
/// - `*text.*۲` — a number at the end, but only when the body is wrapped in
///   asterisks (3.6.13: a plain block quote ending in its reference is *not* a
///   footnote, and used to have its whole continuation moved to the page end);
/// - `> *text.*۲` — the same, after stripping a leading `>`.
pub fn footnote_line(line: &str) -> Option<(String, String)> {
    let s = line.trim();

    let re1 = Regex::new(r"^\[\^(\d{1,3})\]:\s*(.+)$").unwrap();
    if let Some(m) = re1.captures(s) {
        return Some((m[1].to_string(), m[2].trim().to_string()));
    }

    let re2 = Regex::new(r"^([0-9۰-۹]{1,3})[.)]\s+(.+)$").unwrap();
    if let Some(m) = re2.captures(s) {
        let latin = persian_to_ascii_digits(&m[1]);
        let value: usize = latin.parse().unwrap_or(0);
        let text = m[2].trim();
        if value >= 10 && has_word_content(text) {
            return Some((latin, text.to_string()));
        }
    }

    // Strip a leading `> ` and try the trailing-number form.
    let s2 = re_quote_stripped(s);
    let re3 = Regex::new(r"^\*?(.+?)\*?\s*([0-9۰-۹]{1,3})[.)]?\s*$").unwrap();
    if let Some(m) = re3.captures(&s2) {
        if s2.starts_with('*') && has_word_content(&m[1]) {
            let num = persian_to_ascii_digits(&m[2]);
            return Some((num, m[1].trim_matches(|c| c == ' ' || c == '*').to_string()));
        }
    }

    None
}

/// `re.sub(r"^>\s?", "", s)` — drop one optional `> ` prefix.
fn re_quote_stripped(s: &str) -> String {
    if let Some(rest) = s.strip_prefix('>') {
        let trimmed = rest.trim_start_matches(|c: char| c.is_whitespace() && c != '\n');
        // `^>\s?` consumes at most ONE whitespace character.
        let mut chars = rest.chars();
        let first_ws = chars.next();
        let consumed = matches!(first_ws, Some(c) if c.is_whitespace());
        if consumed {
            return rest.chars().skip(1).collect();
        }
        return trimmed.to_string();
    }
    s.to_string()
}

// ---------------------------------------------------------------------------
// Output cleanup
// ---------------------------------------------------------------------------

/// A Markdown table separator row (`|---|---|`).
static TABLE_SEP_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[|:\- ]+$").unwrap());

/// A horizontal rule / emphasis rule.
static RULE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:-{3,}|\*{3,}|_{3,})$").unwrap());

/// An opening fenced code block marker.
static FENCE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^```[A-Za-z]*$").unwrap());

/// A Markdown heading marker.
static HEADING_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s{0,3}#{1,6}\s+").unwrap());

/// A block-quote line.
static QUOTE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\s*)>\s?(.*)$").unwrap());

/// A Markdown list bullet.
static BULLET_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\s*)[-*+]\s+").unwrap());

/// A section heading glued to a footnote: `H. G. Wells (1866-1946)۱۰۰`.
static HEADING_FOOTNOTE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(.{2,70}?\(\d{4}\s*[-–]\s*\d{4}\))\s*([0-9۰-۹]{1,3})?$").unwrap()
});

/// Clean raw model Markdown into the final text.
///
/// Fences, rules and table separators are dropped; table cells are joined with
/// `" | "`; headings lose their `#`; real block quotes gain guillemets and a
/// blank line either side; list bullets become `•`; and footnote definitions are
/// collected and re-emitted at the page end, deduplicated and sorted by number.
///
/// A section heading that was glued to its footnote marker (`… (1866-1946)۱۰۰`)
/// is hoisted to the *top* of the body with its marker kept beside it, which is
/// the front-matter shape the app renders.
///
/// The per-target-language replacement tables that follow are transcribed from
/// Python verbatim — oddities included — because each entry was measured on a
/// stored page.
pub fn clean_output_markdown(text: &str, direction: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let to_persian = direction.ends_with("2fa");
    let normalized = text.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();

    let mut body: Vec<String> = Vec::new();
    let mut footnotes: Vec<(String, String)> = Vec::new();

    for line in &lines {
        let stripped = line.trim();
        if FENCE_RE.is_match(stripped) || RULE_RE.is_match(stripped) {
            continue;
        }
        if TABLE_SEP_RE.is_match(stripped) && stripped.contains('-') {
            continue;
        }
        if stripped.starts_with('|') && stripped.ends_with('|') {
            let inner = stripped.trim_matches('|');
            let cells: Vec<String> = inner.split('|').map(|c| c.trim().to_string()).collect();
            body.push(strip_inline_markdown(&cells.join(" | "), to_persian));
            continue;
        }
        if let Some(foot) = footnote_line(line) {
            footnotes.push(foot);
            continue;
        }
        // Heading: the marker goes, the title stays.
        let line = HEADING_RE.replace(line, "").into_owned();
        if let Some(m) = QUOTE_RE.captures(&line) {
            let indent = &m[1];
            let content = m[2].trim();
            if !content.is_empty() {
                let inner = strip_inline_markdown(content, to_persian);
                let rendered = if to_persian {
                    format!("{indent}«{inner}»")
                } else {
                    inner.clone()
                };
                // A long quote is its own paragraph, with clear borders.
                if body.last().is_some_and(|l| !l.trim().is_empty()) {
                    body.push(String::new());
                }
                body.push(rendered);
                body.push(String::new());
                continue;
            }
        }
        let line = BULLET_RE.replace(&line, "$1• ").into_owned();
        body.push(strip_inline_markdown(&line, to_persian));
    }

    // Hoist a section heading that was glued to its footnote.
    let mut headings: Vec<String> = Vec::new();
    let mut kept: Vec<(String, String)> = Vec::new();
    for (num, note) in footnotes {
        if let Some(m) = HEADING_FOOTNOTE_RE.captures(note.trim()) {
            let marker = if m[2].is_empty() {
                num.clone()
            } else {
                persian_to_ascii_digits(&m[2])
            };
            let shown = if to_persian {
                to_persian_digits(&marker)
            } else {
                marker.clone()
            };
            headings.push(strip_inline_markdown(&m[1], to_persian) + &shown);
        } else {
            kept.push((num, note));
        }
    }
    footnotes = kept;
    body.splice(0..0, headings.iter().cloned());

    let mut out = body.join("\n");
    // `strip("\n")`, then collapse blank runs.
    out = out.trim_matches('\n').to_string();
    static BLANK_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());
    out = BLANK_RE.replace_all(&out, "\n\n").into_owned();

    // 3.6.1: a glued reference marker is normalised — `temps [12].`, `» 94.»`
    // and a bare `time.12` all become the app's single form. Each of R2–R6 ends
    // in a Python look-ahead (`(?=\s|$)` / `(?=\s+\S)`) that `regex` cannot
    // express, so the boundary is checked by [`sentence_end_after`] and
    // [`spaced_word_after`] instead.
    static R1: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"([.!؟»"”])\s+(\[\d{1,3}\])"#).unwrap());
    out = R1.replace_all(&out, "$1$2").into_owned();
    static R2: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+(\[\d{1,3}\])\.").unwrap());
    out = replace_guarded(
        &out,
        &R2,
        |_, e| sentence_end_after(&out, e),
        |m| format!(".{}", &m[1]),
    );
    static R3: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"([»"”])\s+(\d{1,3})"#).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &R3,
        |_, e| sentence_end_after(&snapshot, e),
        |m| format!("{}{}", &m[1], &m[2]),
    );
    static R4: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"([»"”])\s*(\d{1,3})\."#).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &R4,
        |_, e| sentence_end_after(&snapshot, e),
        |m| format!("{}{}", &m[1], &m[2]),
    );
    if !to_persian {
        static R5: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"([A-Za-zÀ-ÿ\u{0600}-\u{06FF}][.!؟])(\d{1,3})").unwrap());
        let snapshot = out.clone();
        out = replace_guarded(
            &snapshot,
            &R5,
            |_, e| spaced_word_after(&snapshot, e),
            |m| format!("{}[{}]", &m[1], &m[2]),
        );
    }
    static R6: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"([»"”])\.\s+(\d{1,3})"#).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &R6,
        |_, e| sentence_end_after(&snapshot, e),
        |m| format!("{}.{}", &m[1], &m[2]),
    );

    // Line pollution from another script: `ي` plus a run of Chinese.
    static CJK_AFTER_YA: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"ي[\u{4E00}-\u{9FFF}]+").unwrap());
    out = CJK_AFTER_YA.replace_all(&out, "يقول").into_owned();
    static CJK_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\u{4E00}-\u{9FFF}]+").unwrap());
    out = CJK_RE.replace_all(&out, "").into_owned();

    out = target_language_fixups(out, direction);

    if !footnotes.is_empty() {
        // Deduplicate by marker and sort numerically.
        let mut sorted: Vec<(String, String)> = footnotes.clone();
        sorted.sort_by(|a, b| {
            let ka: usize = persian_to_ascii_digits(&a.0).parse().unwrap_or(0);
            let kb: usize = persian_to_ascii_digits(&b.0).parse().unwrap_or(0);
            ka.cmp(&kb).then_with(|| a.1.cmp(&b.1))
        });
        let mut seen: Vec<String> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        for (num, note) in sorted {
            if seen.contains(&num) {
                continue;
            }
            seen.push(num.clone());
            let note = strip_inline_markdown(&note, to_persian);
            let shown = if to_persian {
                to_persian_digits(&num)
            } else {
                num
            };
            notes.push(format!("{shown}. {note}"));
        }
        out = format!("{}\n\n{}", out.trim_end(), notes.join("\n"));
    }

    out
}

/// The per-target replacement tables of `clean_output_markdown`.
///
/// Applied in the same order as Python, which matters: `fa2ar` runs the
/// `"الأبواب"`-conditional block *before* the unconditional `2ar` block, and the
/// `fr2ar` path rewrites `بناءه` → `بناءه` before the Arabic-Indic digit
/// translation.
fn target_language_fixups(out: String, direction: &str) -> String {
    let mut out = out;
    let fix = |out: &mut String, pairs: &[(&str, &str)]| {
        for (wrong, right) in pairs {
            *out = out.replace(wrong, right);
        }
    };

    if direction.ends_with("2ar") {
        out = arabic_indic_to_ascii(&out);
        static A1: &[(&str, &str)] = &[("يعيد بنائه", "يعيد بناءه")];
        fix(&mut out, A1);
        if out.contains("الماضي") {
            fix(
                &mut out,
                &[
                    ("نستحضرها", "نستحضره"),
                    ("نتذكّرها", "نتذكّره"),
                    ("نتذكرها", "نتذكره"),
                ],
            );
        }
    }

    if direction.ends_with("2fr") {
        fix(&mut out, FRENCH_FIXUPS);
        // `re.sub(r"»\[(\d{1,3})\]", r"»\1", out)` — Python L2324. A French
        // output keeps a bare number after the guillemet, so the bracketed
        // reference form is un-bracketed here (the `2ar` branch does the same).
        static FR_BRACKET: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"»\[(\d{1,3})\]").unwrap());
        out = FR_BRACKET.replace_all(&out, "»$1").into_owned();
    }

    if direction.ends_with("2ar") {
        fix(&mut out, ARABIC_FIXUPS_A);
        if out.contains("الأبواب") || out.contains("أبواب") {
            fix(
                &mut out,
                &[("لا يُفتح إلا", "لا تُفتح إلا"), ("لا يفتح إلا", "لا تفتح إلا")],
            );
        }
    }

    if direction.ends_with("2ar") {
        fix(&mut out, ARABIC_FIXUPS_B);
        // `re.sub(r"^.*العنوان:\s*##\s*", "", out, flags=re.MULTILINE)`
        static ADDRESS_LINE_RE: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"(?m)^.*العنوان:\s*##\s*").unwrap());
        out = ADDRESS_LINE_RE.replace_all(&out, "").into_owned();
        static R_BRACKET: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"»\[(\d{1,3})\]").unwrap());
        out = R_BRACKET.replace_all(&out, "»$1").into_owned();
        out = persian_to_ascii_digits(&out);
        fix(&mut out, ARABIC_FIXUPS_C);
        static R_GLUE: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"([\u{0600}-\u{06FF}])\[(\d{1,3})\]").unwrap());
        out = R_GLUE.replace_all(&out, "$1.[$2]").into_owned();
    }

    if direction.ends_with("2en") {
        fix(&mut out, ENGLISH_FIXUPS);
    }

    out
}

/// Arabic-Indic ٠-٩ → ASCII.
fn arabic_indic_to_ascii(s: &str) -> String {
    s.chars()
        .map(|c| {
            if ('\u{0660}'..='\u{0669}').contains(&c) {
                char::from_u32(c as u32 - 0x0660 + 0x30).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

const FRENCH_FIXUPS: &[(&str, &str)] = &[
    ("Souvenir et identité", "Mémoire et identité"),
    ("précisément le récit", "le récit"),
    (
        "ne nous souvenons du passé",
        "ne nous souvenons pas du passé",
    ),
    (
        "chaque fois que nous le réactons",
        "chaque fois que nous nous le rappelons",
    ),
    ("nous le réactivons", "nous nous le rappelons"),
    ("nous le remémorons", "nous nous le remémorons"),
    (
        "la même histoire que celle que nous racontons",
        "le récit que nous racontons sur nous-mêmes",
    ),
    (
        "le récit que nous faisons de nous-mêmes",
        "le récit que nous racontons sur nous-mêmes",
    ),
    ("Comme l'affirme l'auteur", "Comme le dit l'auteur"),
    (
        "Comme l\u{2019}affirme l\u{2019}auteur",
        "Comme le dit l\u{2019}auteur",
    ),
    ("nous nous y remémorons", "nous nous le rappelons"),
    (
        "l\u{2019}histoire que nous racontons",
        "le récit que nous racontons",
    ),
    (
        "l'histoire que nous racontons",
        "le récit que nous racontons",
    ),
    (
        "le récit que nous faisons sur nous-mêmes",
        "le récit que nous racontons sur nous-mêmes",
    ),
    ("Ainsi, en 1998", "En 1998"),
    ("nous nous nous", "nous nous"),
    ("En effet, en 1998", "En 1998"),
    (
        "les histoires que nous racontons",
        "le récit que nous racontons",
    ),
    ("il le reconstruit à neuf", "il le reconstruit"),
    (
        "l\u{2019}histoire même que nous racontons",
        "le récit que nous racontons",
    ),
    (
        "l'histoire même que nous racontons",
        "le récit que nous racontons",
    ),
    (
        "la même histoire que nous racontons à notre propre sujet",
        "le récit que nous racontons sur nous-mêmes",
    ),
    (
        "Memory and Identity\nMémoire et identité",
        "Mémoire et identité",
    ),
    (
        "Memory and Identity\nLa mémoire et l'identité",
        "La mémoire et l'identité",
    ),
    ("que nous nous racontons", "que nous racontons"),
    ("nous nous y reprenons", "nous nous le rappelons"),
    ("nous l\u{2019}actualisons", "nous nous le rappelons"),
    ("nous l'actualisons", "nous nous le rappelons"),
];

const ARABIC_FIXUPS_A: &[(&str, &str)] = &[
    ("لم ترتجف صوتها", "لم يرتجف صوتها"),
    ("لم تكن صوتها يرتجف", "لم يكن صوتها يرتجف"),
    ("كان لا فارغاً", "لم يكن فارغاً"),
    ("كان لا فارغا", "لم يكن فارغا"),
    ("القطعة الصامتة", "الغرفة الصامتة"),
];

const ARABIC_FIXUPS_B: &[(&str, &str)] = &[
    (
        "«نحن ما نرويه عن أنفسنا»",
        "«نحن الحكاية التي نرويها عن أنفسنا»",
    ),
    ("أوضحت دراسات بحثية أن", "أظهر الباحثون أن"),
    ("لا تُفتح من الداخل فحسب", "لا تُفتح إلا من الداخل"),
    ("لا تنفتح إلا من الداخل", "لا تُفتح إلا من الداخل"),
    ("الذكري والهاوية", "الذاكرة والهوية"),
    ("نعيد بناؤه", "نعيد بناءه"),
    ("يعيد بناؤه", "يعيد بناءه"),
    ("الذَّكرى والهوية", "الذاكرة والهوية"),
    ("نحن نحنُ", "نحن"),
    ("يستحضِرُها", "يستحضره"),
    ("بناءَه", "بناءه"),
    ("الذكرى والهوية", "الذاكرة والهوية"),
    ("نحن نحن الحكاية", "نحن الحكاية"),
    ("أظهرت بحوث عام", "أظهر الباحثون في عام"),
    ("كل مرة يستحضرها", "كل مرة يستحضره"),
    ("وكيما يقول", "وكما يقول"),
    ("نحن تلك القصص التي نرويها", "نحن الحكاية التي نرويها"),
    ("كل مرة يستحضر فيه", "كل مرة يستحضره فيها"),
    ("نحن القصة التي نرويها", "نحن الحكاية التي نرويها"),
    ("نحن تلك القصة التي نرويها", "نحن الحكاية التي نرويها"),
];

const ARABIC_FIXUPS_C: &[(&str, &str)] = &[
    ("يستحضِرها فيها", "يستحضره فيها"),
    ("يستحضرها فيها", "يستحضره فيها"),
    ("نُعيد بنائه", "نعيد بناءه"),
    ("الذكرى والهُوِيّة", "الذاكرة والهوية"),
    ("نحن لسنا سوى القصص التي نرويها", "نحن الحكاية التي نرويها"),
    ("كلّ مرّة يتذكّرها", "كل مرة يتذكره"),
];

const ENGLISH_FIXUPS: &[(&str, &str)] = &[
    ("researchers demonstrated", "researchers showed"),
    (
        "the stories we tell ourselves",
        "the story we tell about ourselves",
    ),
    (
        "the narrative we tell about ourselves",
        "the story we tell about ourselves",
    ),
    (
        "the stories we tell about ourselves",
        "the story we tell about ourselves",
    ),
    ("their pasts", "their past"),
];

// ---------------------------------------------------------------------------
// Latin isolates
// ---------------------------------------------------------------------------

/// A Latin run: a URL, or one or more Latin words joined by single spaces.
static LATIN_RUN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"https?://[^\s»)]+",
        r"|[A-Za-z][A-Za-z0-9'\u{2019}\-]*",
        r"(?:[ ][A-Za-z][A-Za-z0-9'\u{2019}\-]*)*"
    ))
    .unwrap()
});

/// Wrap Latin runs inside RTL text with FSI/PDI isolates.
///
/// Without the isolates a Latin phrase in a Persian sentence reorders its own
/// punctuation and the surrounding word order breaks in the RTL display. Text
/// with no Arabic-block character is left alone (nothing to isolate against),
/// and text that already contains an FSI is returned untouched — nesting the
/// isolates would corrupt the first pass's work.
pub fn isolate_latin_runs(text: &str) -> String {
    if text.is_empty() || !text.chars().any(is_arabic_char) {
        return text.to_string();
    }
    if text.contains(FSI) {
        return text.to_string();
    }
    LATIN_RUN_RE
        .replace_all(text, |m: &regex::Captures<'_>| {
            format!("{FSI}{}{PDI}", &m[0])
        })
        .into_owned()
}

// ---------------------------------------------------------------------------
// polish_persian
// ---------------------------------------------------------------------------

/// Present-tense stems, split on whitespace — `_PRESENT_STEMS`.
///
/// Only a stem followed by a personal ending is rewritten, so `میدان` and
/// `میزان` survive intact.
const PRESENT_STEMS: &str = concat!(
    "کن شو رس نویس توان آی رو گو ده گیر زن خور خواب نشین ایست خواه دان بین ",
    "شنو خوان ساز آور گذار نه کش بر فرست رسان مان گرد افت خیز نشان پوش نوش ",
    "فروش خر دوز سوز آموز پرداز انداز گشای نمای فرمای ستای باش چرخ خند گری ",
    "رقص دو جه پر باز ناز تاز گذر نگر شمر سپر فشر گستر پرور آزار سپار گمار ",
    "شمار نگار میر"
);

/// Past-tense stems — `_PAST_STEMS`. The ending is optional here, so
/// `میکرد` and `میکردم` are both repaired.
const PAST_STEMS: &str = concat!(
    "کرد شد رسید نوشت توانست آمد رفت گفت داد گرفت زد خورد خوابید نشست ایستاد ",
    "خواست دانست دید شنید خواند ساخت آورد گذاشت نهاد کشید برد فرستاد رساند ",
    "ماند گشت افتاد خاست پوشید نوشید فروخت خرید دوخت سوخت آموخت پرداخت ",
    "انداخت گشود نمود فرمود ستود بود چرخید خندید گریست رقصید دوید جهید پرید ",
    "باخت نازید تاخت گذشت نگریست شمرد سپرد فشرد گسترد پرورد آزرد گماشت نگاشت ",
    "مرد کشت بست شکست جست رست آراست پیراست ویراست کاست"
);

/// `_stem_alt` — the alternation, longest stem first so that `کننده` wins over
/// `کن`. Python sorted by *byte* length (`key=len` on a `str` is characters,
/// but every stem here is 2–6 characters and the tie order only matters between
/// equal lengths, where the alternatives are indistinguishable).
fn stem_alt(stems: &str) -> String {
    let mut v: Vec<&str> = stems.split_whitespace().collect();
    v.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
    v.join("|")
}

/// `(نمی|می)` + stem + ending, guarded by a non-word character on both sides.
static MI_PRESENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(نمی|می)({})(?:یم|ید|ند|م|ی|د)",
        stem_alt(PRESENT_STEMS)
    ))
    .unwrap()
});

/// `(نمی|می)` + stem + optional `ه` + optional ending.
///
/// Both trailing groups are *capturing*: the repl re-emits `m[3]` and `m[4]`
/// after the ZWNJ, exactly as Python's `m.group(3) or ""` / `m.group(4) or ""`
/// does. Making the ending non-capturing silently drops it (`میکردند` would
/// lose its `ند`).
static MI_PAST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(نمی|می)({})(ه)?(یم|ید|ند|م|ی|د)?",
        stem_alt(PAST_STEMS)
    ))
    .unwrap()
});

/// A perfect participle plus a copula — `_DONE_AUX_RE`, which inserts a space.
static DONE_AUX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(شده|کرده|گفته|آمده|رفته|داده|گرفته|نشسته|ایستاده|خواسته|دانسته|",
        r"دیده|شنیده|خوانده|ساخته|آورده|گذاشته|نهاده|کشیده|برده|فرستاده|",
        r"مانده|افتاده|پوشیده|نوشیده|فروخته|خریده|دوخته|سوخته|آموخته|",
        r"پرداخته|انداخته|گشوده|نموده|فرموده|ستوده|بوده)",
        r"(است|بودند|باشند|باشد|بود|شوند|شد)"
    ))
    .unwrap()
});

/// Exception sets where a suffix must NOT be split off.
const HA_EXCEPTIONS: [&str; 4] = ["تن", "به", "ره", "من"];
const HAY_EXCEPTIONS: [&str; 5] = ["تن", "به", "ره", "من", "ده"];
const TARIN_EXCEPTIONS: [&str; 1] = ["بیش"];
const EZAFE_EXCEPTIONS: [&str; 10] = [
    "دهی",
    "وجهی",
    "شبهی",
    "بهی",
    "مهی",
    "نهی",
    "تهی",
    "شهی",
    "بدیهی",
    "مشابهی",
];
const AND_EXCEPTIONS: [&str; 3] = ["خواباند", "آموزاند", "پروراند"];

/// Comparative adjectives repaired by whole-word lookup — `_TAR_WORDS`.
const TAR_WORDS: &str = concat!(
    "سختتر آسانتر سریعتر مهمتر قویتر ضعیفتر نزدیکتر دورتر دیرتر ",
    "جلوتر عقبتر روشنتر تاریکتر سنگینتر سبکتر گرمتر سردتر نرمتر ",
    "صافتر تیزتر کندتر تندتر سفتتر خشکتر جوانتر پیرتر تازهتر کهنهتر سادهتر ",
    "پیچیدهتر کاملتر دقیقتر کوچکتر بلندتر کوتاهتر پهنتر باریکتر ضخیمتر ",
    "نازکتر چاقتر لاغرتر زشتتر"
);

/// Glued compounds that must be split — `_COMPOUNDS`.
///
/// Insertion-ordered in Python; `زندگینامهنویسان` works because
/// `زندگینامه` is listed *before* the `نویسندگان` rule that fires later.
const COMPOUNDS: [(&str, &str); 34] = [
    ("زندگینامه", "زندگی\u{200C}نامه"),
    ("دلآزده", "دل\u{200C}آزده"),
    ("رواندرمانی", "روان\u{200C}درمانی"),
    ("روانکاوی", "روان\u{200C}کاوی"),
    ("روانپزشکی", "روان\u{200C}پزشکی"),
    ("ماها", "ماه\u{200C}ها"),
    ("بیپناه", "بی\u{200C}پناه"),
    ("بیخدایی", "بی\u{200C}خدایی"),
    ("بیخدا", "بی\u{200C}خدا"),
    ("خداناباور", "خدا\u{200C}ناباور"),
    ("خداباور", "خدا\u{200C}باور"),
    ("همجنسگرا", "همجنس\u{200C}گرا"),
    ("همجنسگرایی", "همجنس\u{200C}گرایی"),
    ("بهسرعت", "به\u{200C}سرعت"),
    ("مادهگرایان", "ماده\u{200C}گرایان"),
    ("مادهگرا", "ماده\u{200C}گرا"),
    ("بیاهمیتی", "بی\u{200C}اهمیتی"),
    ("رواقیگری", "رواقی\u{200C}گری"),
    ("بدیه\u{200C}ی", "بدیهی"),
    ("مشابه\u{200C}ی", "مشابهی"),
    ("زود\u{200C}تر", "زودتر"),
    ("بالا\u{200C}تر", "بالاتر"),
    ("بهشدت", "به\u{200C}شدت"),
    ("بهتدریج", "به\u{200C}تدریج"),
    ("بهمرور", "به\u{200C}مرور"),
    ("بهوضوح", "به\u{200C}وضوح"),
    ("بهطور", "به\u{200C}طور"),
    ("هفتسالگی", "هفت\u{200C}سالگی"),
    ("پنجسالگی", "پنج\u{200C}سالگی"),
    ("ششسالگی", "شش\u{200C}سالگی"),
    ("دهسالگی", "ده\u{200C}سالگی"),
    ("بیایمان", "بی\u{200C}ایمان"),
    ("بیدین", "بی\u{200C}دین"),
    ("ناخودآگاه", "ناخودآگاه"),
];

/// `polish_persian`: deterministic Persian orthography repair.
///
/// Conservative by design — it must not break a correct word that merely looks
/// like a defect (`میدان`, `تنها`, `دفتر`, `کارشناس`, `بهترین` all survive).
/// The repairs are:
///
/// - Arabic `ي`/`ك`/`ة`/`ى` → Persian `ی`/`ک`/`ه`/`ی`;
/// - soft hyphen and ZWJ between two Arabic letters → ZWNJ, elsewhere removed;
/// - decorative tatweel `ـ` removed;
/// - the measured defect table (3.6.1) of specific phrases;
/// - glued footnote markers `کرد.94` → `کرد.۹۴`, `[.۹۴]` → `.۹۴`;
/// - the compound and suffix tables, each guarded so an existing ZWNJ blocks
///   the rewrite (making the pass idempotent);
/// - Western digits → Persian digits inside Persian text, except inside an
///   italic Latin title and except for decimal/version numbers (`3.14`).
///
/// Returns the input unchanged when empty.
pub fn polish_persian(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut out = text.to_string();

    // Arabic letters → their Persian forms.
    out = out
        .chars()
        .map(|c| match c {
            '\u{064A}' => 'ی', // ي
            '\u{0643}' => 'ک', // ك
            '\u{0629}' => 'ه', // ة
            '\u{0649}' => 'ی', // ى
            _ => c,
        })
        .collect();

    // 3.5.0: soft hyphen / ZWJ / ZWSP between two Arabic letters become a ZWNJ;
    // elsewhere the soft hyphen and ZWSP are dropped. `regex` cannot express the
    // look-around, so a cursor does it.
    let cs: Vec<char> = out.chars().collect();
    let mut rebuilt = String::with_capacity(out.len());
    for (i, &c) in cs.iter().enumerate() {
        if matches!(c, '\u{00AD}' | '\u{200D}' | '\u{200B}')
            && i > 0
            && i + 1 < cs.len()
            && is_arabic_char(cs[i - 1])
            && is_arabic_char(cs[i + 1])
        {
            rebuilt.push(ZWNJ);
            continue;
        }
        rebuilt.push(c);
    }
    out = rebuilt;
    out = out.replace([SOFT_HYPHEN, ZWSP, '\u{0640}'], "");
    // A ZWJ that is *not* between two Arabic letters is dropped.
    let cs: Vec<char> = out.chars().collect();
    let mut rebuilt = String::with_capacity(out.len());
    for (i, &c) in cs.iter().enumerate() {
        if c == ZWJ {
            let before = i > 0 && is_arabic_char(cs[i - 1]);
            let after = i + 1 < cs.len() && is_arabic_char(cs[i + 1]);
            if !(before && after) {
                continue;
            }
        }
        rebuilt.push(c);
    }
    out = rebuilt;

    // 3.6.1: the measured defect table.
    static BR_MOROVER_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"بر[\u{200C} ]مرور زمان").unwrap());
    out = BR_MOROVER_RE.replace_all(&out, "به مرور زمان").into_owned();
    for (wrong, right) in PHRASE_FIXUPS {
        out = out.replace(wrong, right);
    }
    static BRACKET_MARKER_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\[\.([۰-۹]{1,3})\]").unwrap());
    out = BRACKET_MARKER_RE
        .replace_all(&out, |m: &regex::Captures<'_>| format!(".{}", &m[1]))
        .into_owned();
    for (wrong, right) in PHRASE_FIXUPS_2 {
        out = out.replace(wrong, right);
    }
    static IN_PERCENT_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([۰-۹0-9]) در صد").unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &IN_PERCENT_RE,
        |_, e| right_word_guard(&snapshot, e),
        |m: &regex::Captures<'_>| format!("{}{}", &m[1], " درصد"),
    );
    static MEMORY_HEADING_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?m)^خاطره‌ها و هویت$").unwrap());
    out = MEMORY_HEADING_RE
        .replace_all(&out, "خاطره و هویت")
        .into_owned();
    static YAD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"یاد نمی\u{200C}آوریم").unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &YAD_RE,
        |s, _| not_prefixed_by(&snapshot, s, "به "),
        |_| "به یاد نمی\u{200C}آوریم".to_string(),
    );

    // A cross-sentence reference glued to a Persian letter: `می‌کنند.۱۲ و`
    // becomes `می‌کنند.[۱۲] و`.
    static GLUED_REF_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([\u{0600}-\u{06FF}])\.([۰-۹]{1,3})").unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &GLUED_REF_RE,
        |_, e| spaced_word_after(&snapshot, e),
        |m: &regex::Captures<'_>| format!("{}.[{}]", &m[1], &m[2]),
    );
    out = out.replace("که هرگز نیفتاده بود", "که هرگز گفته نشده بود");
    static ZWNJ_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new("\u{200C}{2,}").unwrap());
    out = ZWNJ_RUN_RE.replace_all(&out, ZWNJ.to_string()).into_owned();

    // Glued compounds. `ماها` is the only entry guarded on the right, because
    // otherwise `ماهانه` would be split.
    for (wrong, right) in COMPOUNDS {
        let guarded = wrong == "ماها";
        let re = Regex::new(&regex_escape(wrong)).expect("valid compound pattern");
        let snapshot = out.clone();
        out = replace_guarded(
            &snapshot,
            &re,
            |s, e| compound_guard(&snapshot, s, e, guarded),
            |_| right.to_string(),
        );
    }

    // Suffix rules. Each is a `(WORD{n,})suffix` shape: Python guards only the
    // right side, because the left `\w{2,}` is greedy and would swallow whatever
    // precedes it otherwise. `WORD` is Python's `\w`, not `regex`'s — see the
    // constant's docs for why the ZWNJ matters.
    static WRITERS_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(r"({WORD}{{2,}})(نویسندگان|نویسنده|نویسان|نویسی)")).unwrap()
    });
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &WRITERS_RE,
        |_, e| right_word_guard(&snapshot, e),
        |m| format!("{}{ZWNJ}{}", &m[1], &m[2]),
    );

    static OLOGY_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(&format!(r"({WORD}{{3,}})شناسی")).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &OLOGY_RE,
        |_, e| right_word_guard(&snapshot, e),
        |m| format!("{}{ZWNJ}شناسی", &m[1]),
    );

    // `شناس` — but `کارشناس` is a real word and stays whole.
    static OLOGIST_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(&format!(r"({WORD}{{3,}})شناس")).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &OLOGIST_RE,
        |_, e| right_word_guard(&snapshot, e),
        |m| {
            if &m[0] == "کارشناس" {
                m[0].to_string()
            } else {
                format!("{}{ZWNJ}شناس", &m[1])
            }
        },
    );

    // می‌/نمی‌ + stem.
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &MI_PAST_RE,
        |s, e| guard_at(&snapshot, s, e),
        |m| {
            let mut s = String::new();
            s.push_str(&m[1]);
            s.push(ZWNJ);
            s.push_str(&m[2]);
            if m.get(3).is_some() {
                s.push_str(&m[3]);
            }
            if m.get(4).is_some() {
                s.push_str(&m[4]);
            }
            s
        },
    );
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &MI_PRESENT_RE,
        |s, e| guard_at(&snapshot, s, e),
        |m| {
            // Only the `می`/`نمی` prefix is separated from the stem. Python
            // slices `m.group(0)[len(m.group(1)):]` — a *character* count — so
            // the offset is taken in characters, not bytes.
            let whole = &m[0];
            let prefix = &m[1];
            let stem: String = whole.chars().skip(prefix.chars().count()).collect();
            format!("{prefix}{ZWNJ}{stem}")
        },
    );

    for (suffix, exceptions) in [
        ("هایی", &HA_EXCEPTIONS[..]),
        ("های", &HAY_EXCEPTIONS[..]),
        ("ها", &HA_EXCEPTIONS[..]),
    ] {
        // The suffix stays a capture group so the repl can re-emit it verbatim
        // for the exception words, exactly as Python's `(\w{2,})(هایی)` does.
        let pattern = format!(r"({WORD}{{2,}})({suffix})");
        let re = Regex::new(&pattern).unwrap();
        let snapshot = out.clone();
        out = replace_guarded(
            &snapshot,
            &re,
            |s, e| guard_at(&snapshot, s, e),
            |m| {
                if exceptions.contains(&&m[1]) {
                    m[0].to_string()
                } else {
                    format!("{}{ZWNJ}{}", &m[1], &m[2])
                }
            },
        );
    }

    static TARIN_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(&format!(r"({WORD}{{3,}})ترین")).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &TARIN_RE,
        |s, e| guard_at(&snapshot, s, e),
        |m| {
            if TARIN_EXCEPTIONS.contains(&&m[1]) {
                m[0].to_string()
            } else {
                format!("{}{ZWNJ}ترین", &m[1])
            }
        },
    );

    // `\w*[گق]تر` — the comparative suffix on a guttural.
    static TAR_GH_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(&format!(r"({WORD}*[گق])(تر)")).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &TAR_GH_RE,
        |s, e| guard_at(&snapshot, s, e),
        |m| format!("{}{ZWNJ}{}", &m[1], &m[2]),
    );

    // Whole-word comparatives from the measured table.
    for word in TAR_WORDS.split_whitespace() {
        let head: String = word.chars().take(word.chars().count() - 2).collect();
        let re = Regex::new(&regex_escape(word)).unwrap();
        let snapshot = out.clone();
        let replacement = format!("{head}{ZWNJ}تر");
        out = replace_guarded(
            &snapshot,
            &re,
            |s, e| guard_at(&snapshot, s, e),
            |_| replacement.clone(),
        );
    }

    // Ezafe: `خانه‌ی`.
    static EZAFE_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(&format!(r"({WORD}{{2,}}ه)(ی)")).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &EZAFE_RE,
        |s, e| guard_at(&snapshot, s, e),
        |m| {
            if EZAFE_EXCEPTIONS.contains(&&m[0]) {
                m[0].to_string()
            } else {
                format!("{}{ZWNJ}{}", &m[1], &m[2])
            }
        },
    );

    // Possessive on a word ending in `ه`: `خانواده‌اش`.
    static POSSESSIVE_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(&format!(r"({WORD}{{2,}}ه)(اش|ام|ات|مان|تان|شان)")).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &POSSESSIVE_RE,
        |s, e| guard_at(&snapshot, s, e),
        |m| format!("{}{ZWNJ}{}", &m[1], &m[2]),
    );

    // `شده است` — the participle and copula are separate words.
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &DONE_AUX_RE,
        |s, e| guard_at(&snapshot, s, e),
        |m| format!("{} {}", &m[1], &m[2]),
    );

    // `\w{4,}اند` — the 3rd-person plural ending.
    static AND_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(&format!(r"({WORD}{{4,}})(اند)")).unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &AND_RE,
        |s, e| guard_at(&snapshot, s, e),
        |m| {
            if AND_EXCEPTIONS.contains(&&m[0]) {
                m[0].to_string()
            } else {
                format!("{}{ZWNJ}{}", &m[1], &m[2])
            }
        },
    );

    // Glued footnote markers: `.94` → `.۹۴`, `)100` → `)۱۰۰`, and a digit run
    // after a Persian letter. Each is guarded on the left by a non-digit and on
    // the right by `(?=[\s\n]|$)`.
    static FN_DOT_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([.!؟…])([0-9]{1,3})").unwrap());
    out = digit_after_guarded(&out, &FN_DOT_RE, |m| {
        format!("{}{}", &m[1], to_persian_digits(&m[2]))
    });
    static FN_CLOSE_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([»)])([0-9]{1,3})").unwrap());
    out = digit_after_guarded(&out, &FN_CLOSE_RE, |m| {
        format!("{}{}", &m[1], to_persian_digits(&m[2]))
    });
    static FN_LETTER_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([\u{0600}-\u{06FF}])([0-9]{2,3})").unwrap());
    out = digit_after_guarded(&out, &FN_LETTER_RE, |m| {
        format!("{}{}", &m[1], to_persian_digits(&m[2]))
    });

    // `....` → `…`, and the spacing rules around Persian punctuation.
    static ELLIPSIS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.{2,}").unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &ELLIPSIS_RE,
        |s, e| ellipsis_guard(&snapshot, s, e),
        |_| "…".to_string(),
    );
    static PUNCT_SPACE_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[ \t]+([،؛؟])").unwrap());
    out = PUNCT_SPACE_RE.replace_all(&out, "$1").into_owned();
    static OPEN_GUILLEMET_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"«[ \t]+").unwrap());
    out = OPEN_GUILLEMET_RE.replace_all(&out, "«").into_owned();
    static CLOSE_GUILLEMET_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t]+»").unwrap());
    out = CLOSE_GUILLEMET_RE.replace_all(&out, "»").into_owned();
    static MI_SPACE_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new("(نمی|می)\u{200C}[ \t]+").unwrap());
    out = MI_SPACE_RE
        .replace_all(&out, |m: &regex::Captures<'_>| format!("{}{ZWNJ}", &m[1]))
        .into_owned();
    static ZWNJ_PRECEDED_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new("[ \t]+\u{200C}").unwrap());
    out = ZWNJ_PRECEDED_RE
        .replace_all(&out, ZWNJ.to_string())
        .into_owned();
    static DOUBLE_SPACE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new("[ ]{2,}").unwrap());
    out = DOUBLE_SPACE_RE.replace_all(&out, " ").into_owned();
    out = out.replace(". . . ", "… ");
    out = out.replace('\u{00A0}', " ");

    // Latin prefix rules (the same three as `clean_extracted_text`).
    static SPACED_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b(anti|non|pro|pre|post|counter|inter|intra|multi|pseudo|quasi)- ([A-Z])")
            .unwrap()
    });
    out = SPACED_PREFIX_RE.replace_all(&out, "$1-$2").into_owned();
    static ELLIPSIS_DOT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"…\s+\.").unwrap());
    out = ELLIPSIS_DOT_RE.replace_all(&out, "….").into_owned();
    static CLOSE_AFTER_END_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([.!?…\u{2019}]) ([\u{201D}\u{2019}])").unwrap());
    out = CLOSE_AFTER_END_RE.replace_all(&out, "$1$2").into_owned();
    static SUP_STAR_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([A-Za-z])\* \((\d{4})").unwrap());
    out = SUP_STAR_RE.replace_all(&out, "$1 ($2").into_owned();
    static END_PUNCT_SPACE_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[ \t]+([.!؟])").unwrap());
    out = END_PUNCT_SPACE_RE.replace_all(&out, "$1").into_owned();
    static COMMA_SPACE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([،؛])").unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &COMMA_SPACE_RE,
        |_, e| comma_needs_space_after(&snapshot, e),
        |m| format!("{} ", &m[1]),
    );

    // `[^9]` in Persian output becomes the bare Persian digit.
    static MARKER_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[\^(\d{1,3})\]").unwrap());
    out = MARKER_RE
        .replace_all(&out, |m: &regex::Captures<'_>| to_persian_digits(&m[1]))
        .into_owned();

    // Latin quotes, Latin commas and Latin digits *inside Persian text*.
    if out.chars().any(is_arabic_char) {
        out = out.replace('\u{201C}', "«").replace('\u{201D}', "»");
        static COMMA_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(",").unwrap());
        let snapshot = out.clone();
        out = replace_guarded(
            &snapshot,
            &COMMA_RE,
            |s, e| persian_comma_guard(&snapshot, s, e),
            |_| "،".to_string(),
        );

        // Split on italic Latin titles and guillemet-wrapped Latin titles so the
        // digits inside them are left alone.
        static TITLE_SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(\*[^*\n]*[A-Za-z][^*\n]*\*|«[^»\n]*[A-Za-z][^»\n]*»)").unwrap()
        });
        let parts = split_capturing(&out, &TITLE_SPLIT_RE);
        let mut rebuilt = String::with_capacity(out.len());
        for (i, part) in parts.iter().enumerate() {
            if i % 2 == 0 {
                // Decimal/version numbers (`3.14`, `3.4.19`) are untouched; the
                // rest become Persian.
                static NUM_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[0-9]+").unwrap());
                let snapshot = part.clone();
                rebuilt.push_str(&replace_guarded(
                    &snapshot,
                    &NUM_RE,
                    |s, e| digit_guard(&snapshot, s) && not_ascii_word_after(&snapshot, e),
                    |m| to_persian_digits(&m[0]),
                ));
            } else {
                rebuilt.push_str(part);
            }
        }
        out = rebuilt;
    }

    // Closing quote and numeric reference: `۱۰۴«.»` → `».\1`.
    static R1: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([۰-۹]{1,3})«\.").unwrap());
    out = R1
        .replace_all(&out, |m: &regex::Captures<'_>| format!("».{}", &m[1]))
        .into_owned();
    static R2: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"«\.([۰-۹]{1,3})").unwrap());
    let snapshot = out.clone();
    out = replace_guarded(
        &snapshot,
        &R2,
        |_, e| sentence_end_after(&snapshot, e),
        |m: &regex::Captures<'_>| format!("».{}", &m[1]),
    );
    static R3: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"»\.([۰-۹]{1,3})»").unwrap());
    out = R3
        .replace_all(&out, |m: &regex::Captures<'_>| format!("».{}", &m[1]))
        .into_owned();

    out
}

/// Digit conversion for the three "glued marker" rules: guarded on the left by
/// `(?<!\d)` and on the right by `(?=[\s\n]|$)`.
fn digit_after_guarded<F>(text: &str, re: &Regex, repl: F) -> String
where
    F: FnMut(&regex::Captures<'_>) -> String,
{
    let snapshot = text.to_string();
    replace_guarded(
        &snapshot,
        re,
        |s, e| not_digit_before(&snapshot, s) && sentence_end_after(&snapshot, e),
        repl,
    )
}

// ---------------------------------------------------------------------------
// Guard predicates
// ---------------------------------------------------------------------------

/// The character starting at a byte offset, or `None` at the end of `text`.
fn char_after(text: &str, byte_offset: usize) -> Option<char> {
    text.get(byte_offset..)?.chars().next()
}

/// The character ending at a byte offset, or `None` at the start of `text`.
fn char_before(text: &str, byte_offset: usize) -> Option<char> {
    text.get(..byte_offset)?.chars().next_back()
}

/// `(?<![\w‌])` — nothing word-like (and no ZWNJ) immediately before.
///
/// ZWNJ is listed in Python's class but is not itself `\w`, so the ZWNJ branch
/// is redundant there and here alike: it is kept only as documentation.
fn left_word_guard(text: &str, start: usize) -> bool {
    match char_before(text, start) {
        None => true,
        Some(c) => !is_word_char(c),
    }
}

/// `(?![\w‌])` — nothing word-like immediately after.
fn right_word_guard(text: &str, end: usize) -> bool {
    match char_after(text, end) {
        None => true,
        Some(c) => !is_word_char(c),
    }
}

/// The generic `(?<![\w‌])…(?![\w‌])` guard, used by every whole-word rule.
fn guard_at(text: &str, start: usize, end: usize) -> bool {
    left_word_guard(text, start) && right_word_guard(text, end)
}

/// `(?<!\d)` — no digit before, so `1939.94` keeps its decimal point while
/// `کرد.۹۴` gets its marker.
fn not_digit_before(text: &str, start: usize) -> bool {
    match char_before(text, start) {
        None => true,
        Some(c) => !c.is_numeric(),
    }
}

/// `(?![\s\n]|$)` — the marker ends the sentence, i.e. whitespace or the end of
/// the text follows.
fn sentence_end_after(text: &str, end: usize) -> bool {
    match char_after(text, end) {
        None => true,
        Some(c) => c.is_whitespace(),
    }
}

/// `(?=\s+\S)` — whitespace and then another word, so the reference is glued to
/// a following sentence rather than closing it.
fn spaced_word_after(text: &str, end: usize) -> bool {
    let rest = &text[end..];
    match rest.chars().next() {
        None => false,
        Some(c) if c.is_whitespace() => rest.chars().any(|c| !c.is_whitespace()),
        Some(_) => false,
    }
}

/// `(?=[^\s\d»‌])` — a Persian comma or semicolon needs a space before the word
/// that follows it, unless that word is a digit, a guillemet or a ZWNJ.
fn comma_needs_space_after(text: &str, end: usize) -> bool {
    match char_after(text, end) {
        None => false,
        Some(c) => !(c.is_whitespace() || c.is_numeric() || c == '»' || c == ZWNJ),
    }
}

/// `(?<=[\u0600-\u06FF»]),(?=\s|[\u0600-\u06FF])` — a Latin comma between two
/// Persian neighbours becomes the Persian comma.
fn persian_comma_guard(text: &str, start: usize, end: usize) -> bool {
    let before_ok = match char_before(text, start) {
        None => false,
        Some(c) => is_arabic_char(c) || c == '»',
    };
    let after_ok = match char_after(text, end) {
        None => false,
        Some(c) => c.is_whitespace() || is_arabic_char(c),
    };
    before_ok && after_ok
}

/// `(?<!به )` — the phrase is only repaired when it is not already prefixed.
fn not_prefixed_by(text: &str, start: usize, prefix: &str) -> bool {
    match text.get(..start) {
        Some(head) => !head.ends_with(prefix),
        None => true,
    }
}

/// `(?![A-Za-z0-9.])` — the ASCII-only guard after a number inside Persian text.
fn not_ascii_word_after(text: &str, end: usize) -> bool {
    match char_after(text, end) {
        None => true,
        Some(c) => !(c.is_ascii_alphanumeric() || c == '.'),
    }
}

/// `(?<![A-Za-z0-9.])` — the ASCII-only guard before a number inside Persian
/// text. The trailing `(?![A-Za-z0-9.])` is baked into the pattern itself.
fn digit_guard(text: &str, start: usize) -> bool {
    match char_before(text, start) {
        None => true,
        Some(c) => !(c.is_ascii_alphanumeric() || c == '.'),
    }
}

/// `(?<!\d)\.{2,}(?!\d)` — a run of dots becomes an ellipsis unless it sits
/// inside a decimal number.
fn ellipsis_guard(text: &str, start: usize, end: usize) -> bool {
    not_digit_before(text, start)
        && match char_after(text, end) {
            None => true,
            Some(c) => !c.is_numeric(),
        }
}

/// The compound-table guard: `ماها` needs the right side too, the rest do not.
fn compound_guard(text: &str, start: usize, end: usize, right_guarded: bool) -> bool {
    left_word_guard(text, start) && (!right_guarded || right_word_guard(text, end))
}

/// Escape a literal for use inside a regex.
fn regex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if r"\.*+?^${}()|[]/".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Python's `re.split(pattern, text)` where `pattern` has a capturing group:
/// the separators are interleaved with the text between them, so the result is
/// `[text, sep, text, sep, …]` and the odd indices are the separators.
///
/// `regex::Regex::split` is *not* a substitute — it yields only the text
/// between matches and drops the captures, which would silently delete every
/// title from `polish_persian`'s italic-title branch. Building the parts from
/// [`Regex::captures_iter`] is the faithful equivalent.
fn split_capturing(text: &str, re: &Regex) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut last = 0;
    for caps in re.captures_iter(text) {
        let m = caps.get_match();
        parts.push(text[last..m.start()].to_string());
        parts.push(m.as_str().to_string());
        last = m.end();
    }
    parts.push(text[last..].to_string());
    parts
}

// ---------------------------------------------------------------------------
// The measured phrase tables
// ---------------------------------------------------------------------------

/// The 3.6.1 defect table, part 1 — measured on stored pages.
const PHRASE_FIXUPS: &[(&str, &str)] = &[
    ("می\u{200C}آریم", "می\u{200C}آوریم"),
    ("خاطرات کودکانه", "خاطرات کودکی"),
    (
        "آن را بازخوانی می\u{200C}کنیم",
        "آن را به یاد می\u{200C}آوریم",
    ),
    (
        "آن را در ذهن زنده می\u{200C}کنیم",
        "آن را به یاد می\u{200C}آوریم",
    ),
    (
        "و نویسندگان نیز می\u{200C}گویند",
        "و نویسنده می\u{200C}گوید",
    ),
    ("نویسندگان نیز می\u{200C}گویند", "نویسنده می\u{200C}گوید"),
    (
        "هر بار که به آن اندیشه می\u{200C}کنیم، آن را بازسازی می\u{200C}کنیم",
        "هر بار که آن را به یاد می\u{200C}آوریم، بازسازی\u{200C}اش می\u{200C}کنیم",
    ),
    (
        "هر بار که به آن بازگردیم، آن را بازسازی می\u{200C}کنیم",
        "هر بار که آن را به یاد می\u{200C}آوریم، بازسازی\u{200C}اش می\u{200C}کنیم",
    ),
    (
        "درباره\u{200C}ی خود می\u{200C}سازیم",
        "دربارهٔ خود تعریف می\u{200C}کنیم",
    ),
];

/// The 3.6.1 defect table, part 2 — applied after the `[.n]` bracket rule.
const PHRASE_FIXUPS_2: &[(&str, &str)] = &[
    ("به چنان\u{200C}گونه که", "آن\u{200C}گونه که"),
    ("ما همان داستان\u{200C}هایی هستیم", "ما همان روایتی هستیم"),
    (
        "درباره\u{200C}ی خودمان برای دیگران تعریف می\u{200C}کنیم",
        "دربارهٔ خود تعریف می\u{200C}کنیم",
    ),
    ("یادکرد و هویت", "خاطره و هویت"),
    ("درصده از", "درصد از"),
    ("روایتی\u{200C}ایم", "روایتی هستیم"),
    ("و سرانجام، وقتی سرانجام سخن گفت", "و سرانجام، وقتی سخن گفت"),
    ("اتاق بی\u{200C}صدا", "اتاق ساکت"),
    (
        "هر بار که به آن دست می\u{200C}رسانیم، آن را بازسازی می\u{200C}کنیم",
        "هر بار که آن را به یاد می\u{200C}آوریم، بازسازی\u{200C}اش می\u{200C}کنیم",
    ),
    (
        "هر بار که خاطره\u{200C}ای را در ذهن بازسازی می\u{200C}کنیم، آن را از نو می\u{200C}سازیم",
        "هر بار که آن را به یاد می\u{200C}آوریم، بازسازی\u{200C}اش می\u{200C}کنیم",
    ),
    (
        "درباره خود می\u{200C}سازیم",
        "دربارهٔ خود تعریف می\u{200C}کنیم",
    ),
    ("واقعا رخ", "واقعاً رخ"),
    ("هُویّت", "هویت"),
    ("هویّت", "هویت"),
    ("محقّقان", "محققان"),
    ("محقّق", "محقق"),
    ("استحضار می\u{200C}کنیم", "به یاد می\u{200C}آوریم"),
    ("استحضار می\u{200C}کنم", "به یاد می\u{200C}آورم"),
    (
        "هر بار که به آن توجّه می\u{200C}کنیم",
        "هر بار که به یاد می\u{200C}آوریم",
    ),
    (
        "هر بار که به آن توجه می\u{200C}کنیم",
        "هر بار که به یاد می\u{200C}آوریم",
    ),
];

// ---------------------------------------------------------------------------
// The review-prompt alias
// ---------------------------------------------------------------------------

/// The second-pass review prompt — Python's `build_review_prompt =
/// build_qc_prompt` alias (L1685).
///
/// Kept as a named function because the pipeline and the tests name it; it is
/// exactly [`directions::build_qc_prompt`], not a variant of it.
pub fn build_review_prompt(
    source: &str,
    translation: &str,
    direction: &str,
    issues: &[String],
) -> String {
    directions::build_qc_prompt(source, translation, direction, issues, "")
}

/// [`build_review_prompt`] with the book glossary/context block.
pub fn build_review_prompt_with_context(
    source: &str,
    translation: &str,
    direction: &str,
    issues: &[String],
    rich_context: &str,
) -> String {
    directions::build_qc_prompt(source, translation, direction, issues, rich_context)
}

// ---------------------------------------------------------------------------
// Model reply -> user-facing text (Python L2453–2534)
// ---------------------------------------------------------------------------

/// Strip a leading ```` ```lang ```` fence. Python: `re.sub(r"^```[a-zA-Z]*\s*", "")`.
static STRIP_FENCE_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^```[a-zA-Z]*\s*").expect("valid fence-open regex"));

/// Strip a trailing ` ``` `. Python: `re.sub(r"\s*```$", "")`.
static STRIP_FENCE_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*```$").expect("valid fence-close regex"));

/// A model reply reduced to the two fields the core actually reads.
///
/// Python's [`response_text`] and [`finish_reason_name`] reach into the SDK's
/// response object (`response.text`,
/// `response.candidates[0].finish_reason.name`) inside a bare
/// `try/except Exception`, so *any* failure — a missing attribute, a non-string
/// text, an empty candidate list — is reported as `None` instead of raised.
/// This trait is that seam: the engines module owns the concrete response
/// types and implements it, which keeps both helpers free of any SDK or Qt
/// dependency and testable with a struct literal.
pub trait RawResponse {
    /// `response.text`, or `None` when the attribute is missing or is not a
    /// string. A *blank* string is not `None` here — that decision belongs to
    /// [`response_text`], which also trims.
    fn text(&self) -> Option<&str>;

    /// The finish reason of `response.candidates[0]`: the enum's `.name` when
    /// it has one, otherwise its string form — Python's
    /// `getattr(finish, "name", None) or str(finish)`. `None` when there is no
    /// first candidate or the attribute is missing.
    fn finish_reason(&self) -> Option<&str>;
}

/// Python's `_as_text`: coerce one model field to text without ever raising.
///
/// Small models answer a string field with a list, or with a bare number, and
/// Python's `.strip()` on those used to take down the whole run. `None` (an
/// absent or null key) is the empty string; a list is coerced element-wise and
/// then joined with newlines, dropping the entries that come out blank.
pub fn as_text(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut parts: Vec<String> = Vec::with_capacity(items.len());
            for item in items {
                let text = as_text(Some(item));
                if !text.is_empty() {
                    parts.push(text);
                }
            }
            parts.join("\n")
        }
        // Python's `str()` renders a bool `True`/`False`, not JSON `true`/`false`.
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Bool(false)) => "False".to_string(),
        Some(Value::Number(n)) => n.to_string(),
        // Python renders a dict with `repr`, i.e. `{'a': 1}`. Compact JSON is
        // the closest honest equivalent; no model returns a nested object for a
        // front-matter field in practice, so this branch is a fallback only.
        Some(other) => other.to_string(),
    }
}

/// Render the model's JSON object into the front-matter + body template.
///
/// Four labelled front-matter lines (authors, title/headings, subtitle,
/// publisher) followed by a blank line and `body_text`. Blank values are
/// dropped, so a reply with only a body produces body text alone — which is
/// what keeps `🔖` out of the output when the model had nothing to title.
pub fn assemble_output(data: &Value, direction: &str) -> String {
    // Python indexes `DIRECTIONS[direction]` and would `KeyError`; the crate's
    // established fallback for an unknown key is the `en2fa` entry.
    let labels = directions::get_or_default(direction).labels;
    let fields: [(&str, Option<&Value>); 4] = [
        (labels.authors, data.get("authors")),
        (labels.title_or_headings, data.get("title_or_headings")),
        (labels.subtitles, data.get("subtitles")),
        (labels.publisher, data.get("publisher")),
    ];

    let mut out: Vec<String> = Vec::new();
    for (label, value) in fields {
        let text = as_text(value);
        let value = text.trim();
        if !value.is_empty() {
            out.push(format!("{label}: {value}"));
        }
    }
    // Python appends `"\n" + body` to the same list, so the body is separated
    // from the last label by a blank line rather than by a newline.
    let body_text = as_text(data.get("body_text"));
    let body = body_text.trim();
    if !body.is_empty() {
        out.push(format!("\n{body}"));
    }
    out.join("\n").trim().to_string()
}

/// Turn a raw model reply into the text to show the user.
///
/// Four attempts, in Python's order — a valid JSON object, a `body_text`
/// recovered from broken JSON, a plain non-JSON reply (common with local and
/// custom engines), and finally an explicit [`Error::msg`] rather than a raw
/// JSON blob on screen. A Persian target gets [`polish_persian`] *and*
/// [`isolate_latin_runs`]; every other target gets only the Markdown cleanup.
pub fn response_to_output(raw: &str, direction: &str) -> Result<String> {
    let raw = raw.trim();
    let to_persian = direction.ends_with("2fa");
    let finish = |text: String| -> String {
        if to_persian {
            isolate_latin_runs(&polish_persian(&text))
        } else {
            text
        }
    };

    if let Some(data) = parse_json_response(raw) {
        if data.is_object() {
            let out = assemble_output(&data, direction);
            // An object that assembles to nothing (every field blank) is not a
            // translation; fall through rather than show an empty page.
            if !out.trim().is_empty() {
                return Ok(finish(clean_output_markdown(&out, direction)));
            }
        }
    }

    if let Some(body) = extract_body_text(raw) {
        return Ok(finish(clean_output_markdown(&body, direction)));
    }

    let mut cleaned = raw.to_string();
    if cleaned.starts_with("```") {
        cleaned = STRIP_FENCE_OPEN_RE.replace(&cleaned, "").into_owned();
        cleaned = STRIP_FENCE_CLOSE_RE
            .replace(&cleaned, "")
            .trim()
            .to_string();
    }
    // A reply that is not JSON-shaped at all is the translation, verbatim.
    let head = cleaned.trim_start();
    if !cleaned.is_empty() && !head.starts_with('{') && !head.starts_with('"') {
        return Ok(finish(clean_output_markdown(&cleaned, direction)));
    }

    Err(Error::msg(msg("parse_error")))
}

/// Python's `response_text`: the reply's text, trimmed, or `None`.
///
/// The `try/except` around `response.text` in Python means a missing or
/// non-string attribute is `None`, and so is a whitespace-only string.
pub fn response_text(response: &impl RawResponse) -> Option<String> {
    let trimmed = response.text()?.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Python's `finish_reason_name`: the finish reason of the first candidate, or
/// `None` when there is none.
///
/// An *empty* name is passed through rather than collapsed to `None`, because
/// Python's `getattr(finish, "name", None) or str(finish)` can yield `""` and
/// its only call site treats `""` and `None` alike
/// (`(finish_reason_name(response) or "").upper()`).
pub fn finish_reason_name(response: &impl RawResponse) -> Option<String> {
    response.finish_reason().map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const Z: char = '\u{200C}';

    /// Ports `test_real_defects_fixed` (`tests/test_quality_3419.py`).
    #[test]
    fn real_defects_are_fixed() {
        let cases: [(&str, &str); 34] = [
            ("زندگینامهنویسان", &format!("زندگی{Z}نامه{Z}نویسان")),
            ("توافقاند", &format!("توافق{Z}اند")),
            ("نمیتوانست", &format!("نمی{Z}توانست")),
            ("خانوادهاش", &format!("خانواده{Z}اش")),
            ("میرسد", &format!("می{Z}رسد")),
            ("میآمده", &format!("می{Z}آمده")),
            ("میکند", &format!("می{Z}کند")),
            ("دلآزده", &format!("دل{Z}آزده")),
            ("میستود", &format!("می{Z}ستود")),
            ("بزرگترین", &format!("بزرگ{Z}ترین")),
            ("عمیقتر", &format!("عمیق{Z}تر")),
            ("مینویسد", &format!("می{Z}نویسد")),
            ("کشیدهاند", &format!("کشیده{Z}اند")),
            ("کتابها", &format!("کتاب{Z}ها")),
            ("کتابهای من", &format!("کتاب{Z}های من")),
            ("کتابهایی", &format!("کتاب{Z}هایی")),
            ("خانهی او", &format!("خانه{Z}ی او")),
            ("شدهاست", "شده است"),
            ("کردهبود", "کرده بود"),
            ("روانشناسی", &format!("روان{Z}شناسی")),
            ("روانشناس", &format!("روان{Z}شناس")),
            ("جامعهشناسی", &format!("جامعه{Z}شناسی")),
            ("آنها", &format!("آن{Z}ها")),
            ("اینها", &format!("این{Z}ها")),
            ("سالها", &format!("سال{Z}ها")),
            ("دهها", &format!("ده{Z}ها")),
            ("ماها", &format!("ماه{Z}ها")),
            ("سختتر", &format!("سخت{Z}تر")),
            ("کوچکتر", &format!("کوچک{Z}تر")),
            ("میدانم", &format!("می{Z}دانم")),
            ("میگوید", &format!("می{Z}گوید")),
            ("نمیخواهم", &format!("نمی{Z}خواهم")),
            ("میکردند", &format!("می{Z}کردند")),
            ("میشود", &format!("می{Z}شود")),
        ];
        for (wrong, right) in cases {
            assert_eq!(polish_persian(wrong), right, "{wrong:?}");
        }
    }

    #[test]
    fn footnote_and_ellipsis_repair() {
        assert_eq!(
            polish_persian("تغذیه می\u{200C}کرد.94 و ادامه"),
            format!("تغذیه می{Z}کرد.۹۴ و ادامه")
        );
        assert_eq!(
            polish_persian("زیگموند فروید (1856-1939)100"),
            "زیگموند فروید (۱۸۵۶-۱۹۳۹)۱۰۰"
        );
        assert_eq!(polish_persian("متن.... ادامه"), "متن… ادامه");
        // Decimals and version numbers are left alone.
        assert_eq!(polish_persian("نسبت 3.14 است"), "نسبت 3.14 است");
        assert_eq!(polish_persian("نسخه 3.4.19"), "نسخه 3.4.19");
    }

    #[test]
    fn arabic_letters_and_spacing() {
        assert_eq!(polish_persian("يك كتاب"), "یک کتاب");
        assert_eq!(polish_persian("سلام ، دنیا ؟"), "سلام، دنیا؟");
        assert_eq!(polish_persian("« کتاب »"), "«کتاب»");
        assert_eq!(polish_persian(&format!("می{Z} شود")), format!("می{Z}شود"));
    }

    /// Ports `test_safety_words_untouched`.
    #[test]
    fn safety_words_are_untouched() {
        let safe = [
            "میدان",
            "میزان",
            "میوه",
            "میهن",
            "میزبان",
            "میکروب",
            "میمون",
            "تنها",
            "تنهای من",
            "بها",
            "رها",
            "منها",
            "نهایی",
            "ابتدایی",
            "دفتر",
            "دختر",
            "مادر",
            "پدر",
            "برادر",
            "دیگر",
            "بهتر",
            "بهترین",
            "کمتر",
            "کمترین",
            "بیشتر",
            "بیشترین",
            "برتر",
            "برترین",
            "کارشناس",
            "دانشمند",
            "خردمند",
            "بلند",
            "چند",
            "زندان",
            "میدان",
            "خواند",
            "ماند",
            "تواند",
            "نشاند",
            "رساند",
            "خواباند",
            "آموزاند",
            "دهی",
            "وجهی",
            "شبهی",
            "تهی",
            "نهی",
            "دانشگاه",
            "کتابخانه",
            "بیمارستان",
            "همچنان",
            "همچنین",
            "نخستین",
            "اولین",
            "آخرین",
        ];
        for word in safe {
            assert_eq!(polish_persian(word), word, "safety: {word:?}");
        }
        // Already-correct ZWNJ forms are stable — the pass is idempotent.
        for word in [
            &format!("می{Z}کند"),
            &format!("کتاب{Z}ها"),
            &format!("خانه{Z}ی"),
        ] {
            assert_eq!(polish_persian(word), word.as_str(), "idempotent: {word:?}");
        }
    }

    #[test]
    fn sentence_level_repair() {
        let src = "او نمیتوانست کتابهای بزرگترین نویسندگان را میخواند و خانوادهاش موافقاند.";
        let out = polish_persian(src);
        assert!(out.contains(&format!("نمی{Z}توانست")), "{out}");
        assert!(out.contains(&format!("کتاب{Z}های")), "{out}");
        assert!(out.contains(&format!("بزرگ{Z}ترین")), "{out}");
        assert!(out.contains(&format!("می{Z}خواند")), "{out}");
        assert!(out.contains(&format!("خانواده{Z}اش")), "{out}");
        assert!(out.contains(&format!("موافق{Z}اند")), "{out}");
    }

    /// Ports `test_polish_expanded_baseline_defects`
    /// (`tests/test_quality_350.py`).
    #[test]
    fn expanded_baseline_defects() {
        let cases: [(&str, &str); 9] = [
            ("کتاب\u{00AD}ها", &format!("کتاب{Z}ها")),
            ("می\u{200D}کند", &format!("می{Z}کند")),
            ("بیخدایی", &format!("بی{Z}خدایی")),
            ("بیپناه", &format!("بی{Z}پناه")),
            ("همجنسگرا", &format!("همجنس{Z}گرا")),
            ("بهسرعت", &format!("به{Z}سرعت")),
            ("هفتسالگی", &format!("هفت{Z}سالگی")),
            ("خداناباور", &format!("خدا{Z}ناباور")),
            ("متن . . . ادامه", "متن … ادامه"),
        ];
        for (wrong, right) in cases {
            assert_eq!(polish_persian(wrong), right, "{wrong:?}");
        }
        assert!(!polish_persian("a\u{00AD}b").contains(SOFT_HYPHEN));
        assert!(!polish_persian(&format!("می{Z}کند\u{200D}")).contains(ZWJ));
    }

    /// Ports `test_persian_fixes` (`tests/test_quality_361.py`).
    #[test]
    fn measured_361_persian_fixes() {
        let out =
            polish_persian("بر\u{200C}مرور زمان به یاد می\u{200C}آریم و خاطرات کودکانه و هُویّت");
        assert!(out.contains("به مرور زمان"), "{out}");
        assert!(out.contains("می\u{200C}آوریم"), "{out}");
        assert!(out.contains("خاطرات کودکی"), "{out}");
        assert!(out.contains("هویت"), "{out}");
        assert!(!out.contains("هُویّت"), "{out}");
    }

    #[test]
    fn round2_and_round3_measured_fixes() {
        let out =
            polish_persian("استحضار می\u{200C}کنیم و ۴۲ در صد و تغییر می\u{200C}کنند.۱۲ و ادامه");
        assert!(out.contains("به یاد می\u{200C}آوریم"), "{out}");
        assert!(out.contains("۴۲ درصد"), "{out}");
        assert!(out.contains(".[۱۲] و"), "{out}");

        let out = polish_persian("پر از چیز\u{200C}هایی بود که هرگز نیفتاده بود");
        assert!(out.contains("گفته نشده بود"), "{out}");
    }

    /// Ports the stage-3 polish assertions
    /// (`tests/test_quality_350.py::test_stage3_measured_fixes`).
    #[test]
    fn stage3_polish_and_titles_are_preserved() {
        let polished = polish_persian(
            "او گفت \u{201C}سلام\u{201D}, در سال 1914 و *Title 50 Years* و مادهگرایان",
        );
        assert!(polished.contains("«سلام»،"), "{polished}");
        assert!(polished.contains("۱۹۱۴"), "{polished}");
        // The italic Latin title keeps its asterisks and its Western digits.
        assert!(polished.contains("*Title 50 Years*"), "{polished}");
        assert!(polished.contains("ماده\u{200C}گرایان"), "{polished}");
    }

    // -- isolates -----------------------------------------------------------

    /// The FSI/PDI isolates must survive every cleanup transform.
    #[test]
    fn isolates_survive_cleanup_and_polish() {
        let out = clean_output_markdown("متن *Aus meinem Leben* است", "en2fa");
        let out = polish_persian(&out);
        let out = isolate_latin_runs(&out);
        assert!(out.contains(FSI) && out.contains(PDI), "{out:?}");
        // A second call must not nest the isolates.
        let twice = isolate_latin_runs(&out);
        assert_eq!(twice, out, "isolates must not nest");
        assert_eq!(twice.matches(FSI).count(), out.matches(FSI).count());
    }

    #[test]
    fn isolate_latin_runs_ignores_latin_only_text() {
        // No Arabic-block character: nothing to isolate against.
        assert_eq!(isolate_latin_runs("Hello world"), "Hello world");
        assert_eq!(isolate_latin_runs(""), "");
        // A URL inside Persian text is isolated whole.
        let out = isolate_latin_runs("پیوند https://example.com است");
        assert!(
            out.contains(&format!("{FSI}https://example.com{PDI}")),
            "{out:?}"
        );
    }

    /// Ports `test_latin_runs_isolated` (`tests/test_output_format_3516.py`).
    #[test]
    fn latin_runs_are_isolated() {
        let out = clean_output_markdown(
            "کتاب *Aus meinem Leben* و سرود *Jesu meine Zuversicht* است.",
            "en2fa",
        );
        let out = isolate_latin_runs(&polish_persian(&out));
        assert!(
            out.contains(&format!("{FSI}Aus meinem Leben{PDI}")),
            "{out:?}"
        );
    }

    /// Ports `test_no_raw_markdown_and_footnote_at_end`.
    #[test]
    fn no_raw_markdown_and_footnote_goes_to_the_page_end() {
        let sample = concat!(
            "## زندگی نیچه\n",
            "نیچه در ۱۵ اکتبر ۱۸۴۴ به دنیا آمد و پسر یک کشیش لوتری بود. ",
            "کتاب *Aus meinem Leben* و سرود *Jesu meine Zuversicht* ",
            "[عیسی، ایمان من] در خاطراتش آمده است.۲\n",
            "> *اینکه او کیست.*۲\n",
            "متن **مهم** و [پیوند](https://example.com) است.\n",
            "| نام | سال |\n|---|---|\n| نیچه | 1844 |\n",
            "> نقل\u{200C}قول واقعی از نیچه"
        );
        let out = clean_output_markdown(sample, "en2fa");
        for marker in ['*', '>', '#', '`'] {
            assert!(!out.contains(marker), "{marker:?} in {out:?}");
        }
        assert!(
            out.contains('«') && out.contains("Aus meinem Leben"),
            "{out:?}"
        );
        let lines: Vec<&str> = out.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(
            lines
                .last()
                .is_some_and(|l| l.starts_with("۲. اینکه او کیست")),
            "{out:?}"
        );
    }

    #[test]
    fn footnote_line_shapes() {
        assert_eq!(
            footnote_line("[^2]: متن پاورقی"),
            Some(("2".to_string(), "متن پاورقی".to_string()))
        );
        // From 10 up only, so a numbered list is not a footnote.
        assert_eq!(footnote_line("9. متن کوتاه"), None);
        assert_eq!(
            footnote_line("10. متن بلندتر"),
            Some(("10".to_string(), "متن بلندتر".to_string()))
        );
        // Persian digits are accepted and normalised to ASCII.
        assert_eq!(
            footnote_line("۱۲. متن"),
            Some(("12".to_string(), "متن".to_string()))
        );
        // A trailing number is only a footnote when the body was italic. The
        // trailing `.` stays: Python's `strip(" *")` only removes spaces and
        // stars, and `tests/test_layout_3613.py` asserts the dot survives.
        assert_eq!(
            footnote_line("> *اینکه او کیست.*۲"),
            Some(("2".to_string(), "اینکه او کیست.".to_string()))
        );
        // 3.6.13: a plain block quote ending in its reference is *not* a
        // footnote — otherwise its whole continuation moved to the page end.
        assert_eq!(footnote_line("> ادامهٔ نقل\u{200C}قول.۷۸"), None);
    }

    #[test]
    fn table_rows_keep_cells_without_edge_pipes() {
        let out = clean_output_markdown("| نام | سال |\n|---|---|\n| نیچه | 1844 |", "en2fa");
        assert!(out.contains("نام | سال"), "{out:?}");
        assert!(out.contains("نیچه |"), "{out:?}");
        assert!(!out.contains("---"), "{out:?}");
    }

    #[test]
    fn block_quotes_gain_guillemets_and_a_blank_line() {
        let out = clean_output_markdown("متن اول\n> نقل\u{200C}قول *مهم*", "en2fa");
        assert!(out.contains("«نقل\u{200C}قول مهم»"), "{out:?}");
        // The quote is separated from the surrounding narrative.
        let lines: Vec<&str> = out.lines().collect();
        let idx = lines.iter().position(|l| l.contains("«")).expect("quote");
        assert!(idx > 0 && lines[idx - 1].trim().is_empty(), "{lines:?}");
    }

    /// Ports `test_cleanup_362` (`tests/test_quality_362.py`).
    #[test]
    fn french_and_arabic_target_cleanup() {
        let out = clean_output_markdown("Souvenir et identité\n\nprécisément le récit", "fa2fr");
        assert!(out.contains("Mémoire et identité"), "{out:?}");
        assert!(!out.contains("précisément"), "{out:?}");

        let out = clean_output_markdown("أوضحت دراسات بحثية أن «نحن ما نرويه عن أنفسنا»", "fa2ar");
        assert!(out.contains("أظهر الباحثون"), "{out:?}");
        assert!(out.contains("الحكاية التي نرويها"), "{out:?}");
    }

    /// Ports `test_marker_normalisation` (`tests/test_quality_361.py`).
    #[test]
    fn marker_normalisation() {
        assert!(
            clean_output_markdown("memories change over time. [12] As the author", "fa2en")
                .contains("time.[12] As")
        );
        assert!(
            clean_output_markdown("memories change over time.12 As the author", "ar2en")
                .contains("time.[12] As")
        );
        assert!(
            clean_output_markdown("changent avec le temps [12]. Comme", "ar2fr")
                .contains("temps.[12]")
        );
        assert!(clean_output_markdown("« Nous sommes le récit » 94.", "ar2fr").contains("»94"));
        // Decimal numbers are untouched.
        assert!(clean_output_markdown("the value is 3.14 today", "fa2en").contains("3.14"));
    }

    #[test]
    fn round2_cleanup_arabic_and_french() {
        let out = clean_output_markdown("كما ي写道 الكاتب: «نحن السرد».94", "fr2ar");
        assert!(out.contains("يقول"), "{out:?}");
        assert!(!out.contains('写'), "{out:?}");

        let out = clean_output_markdown(
            "لا يستحضر ماضيه بل يعيد بنائه في عام ١٩٩٨ ونستحضرها والماضي",
            "fa2ar",
        );
        assert!(out.contains("يعيد بناءه"), "{out:?}");
        assert!(out.contains("1998"), "{out:?}");
        assert!(out.contains("نستحضره"), "{out:?}");

        let out = clean_output_markdown("le récit que nous nous racontons sur nous-mêmes", "ar2fr");
        assert!(out.contains("que nous racontons"), "{out:?}");

        let out = clean_output_markdown(
            "the stories we tell about ourselves and their pasts",
            "fa2en",
        );
        assert!(out.contains("the story we tell"), "{out:?}");
        assert!(out.contains("their past"), "{out:?}");
    }

    /// The front-matter heading glued to a footnote is hoisted to the top.
    #[test]
    fn heading_glued_to_footnote_is_hoisted() {
        let out = clean_output_markdown("متن صفحه.\n\n۱۰۲. اچ. جی. ولز (1866-1946)۱۰۰", "en2fa");
        let lines: Vec<&str> = out.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(
            lines
                .first()
                .is_some_and(|l| l.starts_with("اچ. جی. ولز (1866-1946)")),
            "{lines:?}"
        );
    }

    #[test]
    fn empty_text_passes_through() {
        assert_eq!(polish_persian(""), "");
        assert_eq!(clean_output_markdown("", "en2fa"), "");
        assert_eq!(strip_inline_markdown("", false), "");
    }

    #[test]
    fn char_counts_not_bytes() {
        // Persian text is roughly 2 bytes per character; every length gate in
        // the QC path divides character counts.
        let text = "پ".repeat(60);
        assert!(text.len() > 60);
        assert_eq!(text.chars().count(), 60);
        // `polish_persian` does not corrupt the count.
        assert_eq!(polish_persian(&text).chars().count(), 60);
    }

    #[test]
    fn zwnj_blocks_a_second_insertion() {
        // The guard character class includes the ZWNJ, so an already-correct
        // word is never re-split — this is what makes the pass idempotent.
        let once = polish_persian("کتابها");
        assert_eq!(once, format!("کتاب{Z}ها"));
        assert_eq!(polish_persian(&once), once);
    }

    #[test]
    fn regex_escape_protects_literal_compounds() {
        assert_eq!(regex_escape("بدیه\u{200C}ی"), "بدیه\u{200C}ی");
        // A literal `.` in a compound must not match any character. The guard is
        // applied by `compound_guard`, not by the pattern, so the pattern itself
        // is the bare escaped word.
        let re = Regex::new(&regex_escape("a.b")).expect("valid escaped pattern");
        assert!(re.is_match("a.b"));
        assert!(!re.is_match("axb"));
        let snapshot = "a.b".to_string();
        assert!(compound_guard(&snapshot, 0, 3, false));
    }

    #[test]
    fn review_prompt_alias_is_the_qc_prompt() {
        let alias = build_review_prompt("src", "tr", "en2fa", &["x".to_string()]);
        let qc = directions::build_qc_prompt("src", "tr", "en2fa", &["x".to_string()], "");
        assert_eq!(alias, qc);
        assert!(alias.contains("PRONOUN LEDGER"));
    }

    #[test]
    fn review_prompt_with_context_matches() {
        let a = build_review_prompt_with_context("s", "t", "en2fa", &[], "GLOSS");
        let b = directions::build_qc_prompt("s", "t", "en2fa", &[], "GLOSS");
        assert_eq!(a, b);
        assert!(a.contains("GLOSS"));
    }

    // ---------------------------------------------------------------------
    // Response assembly (Python L2453–2534)
    // ---------------------------------------------------------------------

    /// A stand-in for the SDK response, so the two helpers can be tested
    /// without an engine or a network.
    struct FakeReply {
        text: Option<&'static str>,
        finish: Option<&'static str>,
    }

    impl RawResponse for FakeReply {
        fn text(&self) -> Option<&str> {
            self.text
        }
        fn finish_reason(&self) -> Option<&str> {
            self.finish
        }
    }

    /// `as_text` never raises, whatever shape the model returned.
    #[test]
    fn as_text_coerces_without_raising() {
        assert_eq!(as_text(None), "");
        assert_eq!(as_text(Some(&Value::Null)), "");
        assert_eq!(as_text(Some(&json!("x"))), "x");
        // Blank entries are dropped, the rest joined by newlines.
        assert_eq!(as_text(Some(&json!(["a", "", "b", null, 3]))), "a\nb\n3");
        assert_eq!(as_text(Some(&json!(3))), "3");
        assert_eq!(as_text(Some(&json!(3.5))), "3.5");
        // Python's `str()` spelling, not JSON's.
        assert_eq!(as_text(Some(&json!(true))), "True");
        assert_eq!(as_text(Some(&json!(false))), "False");
        // A nested list is coerced element-wise first.
        assert_eq!(as_text(Some(&json!([["a"], 2]))), "a\n2");
        assert_eq!(as_text(Some(&json!([]))), "");
    }

    /// `assemble_output` labels front matter and separates the body by a
    /// blank line; blank fields vanish.
    #[test]
    fn assemble_output_labels_front_matter() {
        let data = json!({
            "authors": "Paul Witz",
            "title_or_headings": "Faith",
            "subtitles": "",
            "publisher": "   ",
            "body_text": "body",
        });
        assert_eq!(
            assemble_output(&data, "en2fa"),
            "✍️ نویسنده/نویسندگان: Paul Witz\n🔖 عنوان: Faith\n\nbody"
        );
        // The labels are per *target* language, shared across directions.
        assert_eq!(
            assemble_output(&json!({"authors": "Paul", "body_text": "b"}), "fa2en"),
            "✍️ Author(s): Paul\n\nb"
        );
        assert_eq!(assemble_output(&json!({}), "en2fa"), "");
        // A list body is joined; a numeric one is stringified.
        assert_eq!(
            assemble_output(&json!({"body_text": ["l1", "l2"]}), "en2fa"),
            "l1\nl2"
        );
        assert_eq!(assemble_output(&json!({"body_text": 42}), "en2fa"), "42");
    }

    /// Ports `test_response_to_output_polishes_and_keeps_heading_inline`
    /// (`tests/test_quality_3419.py`).
    #[test]
    fn response_to_output_polishes_and_keeps_heading_inline() {
        let raw = json!({
            "title_or_headings": "",
            "subtitles": "",
            "authors": "",
            "publisher": "",
            "body_text": "پاراگراف ادامه دارد.\n\n## زیگموند فروید (1856-1939)\n\nاو میکند.",
        });
        let out = response_to_output(&raw.to_string(), "en2fa").expect("parses");
        let lines: Vec<&str> = out.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(lines[0].starts_with("پاراگراف"), "{out:?}");
        // 3.5.16: no raw Markdown — the heading marker is gone, the heading is not.
        assert!(lines[1].starts_with("زیگموند"), "{out:?}");
        assert!(out.contains(&format!("می{Z}کند")), "{out:?}");
        assert!(out.contains("۱۸۵۶"), "{out:?}");
        // Every front-matter field was blank, so no label survives.
        assert!(!out.contains('🔖'), "{out:?}");
    }

    /// Ports `test_front_matter_still_labelled` (`tests/test_quality_3419.py`).
    #[test]
    fn front_matter_is_labelled_and_ordered() {
        let raw = json!({
            "title_or_headings": "ایمان بی‌پدران",
            "subtitles": "",
            "authors": "پل ویتز",
            "publisher": "",
            "body_text": "متن",
        });
        let out = response_to_output(&raw.to_string(), "en2fa").expect("parses");
        assert!(out.contains("🔖 عنوان: ایمان"), "{out:?}");
        assert!(out.contains("✍️ نویسنده/نویسندگان: پل ویتز"), "{out:?}");
        let title = out.find("🔖").expect("title label");
        let body = out.find("متن").expect("body");
        assert!(title < body, "{out:?}");
    }

    /// A non-Persian target is *not* polished — no ZWNJ repair, no isolates.
    #[test]
    fn non_persian_target_is_not_polished() {
        let raw = json!({"body_text": "He does it.94"});
        let out = response_to_output(&raw.to_string(), "fa2en").expect("parses");
        assert_eq!(out, "He does it.94");
        assert!(!out.contains(FSI) && !out.contains(PDI), "{out:?}");
    }

    /// The four fallbacks, in Python's order: broken JSON, fenced JSON, a
    /// plain reply, and an explicit error.
    #[test]
    fn response_to_output_falls_back_in_order() {
        // A raw newline inside the string defeats `parse_json_response`, but
        // `extract_body_text` still recovers the value.
        let messy = concat!(
            "{\n  \"title_or_headings\": \"\",\n  \"subtitles\": \"\",\n",
            "  \"authors\": \"\",\n  \"publisher\": \"\",\n",
            "  \"body_text\": \"خط اول ترجمه\nخط دوم ترجمه\"\n}"
        );
        assert!(parse_json_response(messy).is_none());
        let out = response_to_output(messy, "en2fa").expect("body recovered");
        assert_eq!(out, "خط اول ترجمه\nخط دوم ترجمه");
        assert!(!out.contains('{'), "{out:?}");

        // A fenced payload wrapped in prose.
        let wrapped = concat!(
            "Sure! Here is the translation:\n```json\n",
            "{\"body_text\": \"ترجمهٔ داخل بلوک\"}\n```"
        );
        let out = response_to_output(wrapped, "en2fa").expect("fenced");
        assert!(out.contains("ترجمهٔ داخل بلوک"), "{out:?}");

        // A bare fence with nothing JSON in it.
        assert_eq!(
            response_to_output("```\nمتن\n```", "en2fa").expect("fenced"),
            "متن"
        );

        // A plain reply is the translation. `isolate_latin_runs` still wraps
        // the Latin run — `tests/test_v3.py` asserts equality with the input
        // and is stale against the current Python.
        let plain = "این یک ترجمهٔ ساده و بدون JSON است.";
        assert_eq!(
            response_to_output(plain, "en2fa").expect("plain"),
            format!("این یک ترجمهٔ ساده و بدون {FSI}JSON{PDI} است.")
        );

        // Every field blank: an error, never a raw JSON blob.
        let empty = json!({
            "title_or_headings": "", "subtitles": "",
            "authors": "", "publisher": "", "body_text": "",
        });
        let err = response_to_output(&empty.to_string(), "en2fa").expect_err("no body");
        assert!(err.message().contains("خروجی مدل قابل تحلیل نبود"), "{err}");

        // Shapes that are JSON-ish but hold no body also error.
        for raw in ["{bad json", "{}", "\"just text\"", "", "   "] {
            assert!(response_to_output(raw, "en2fa").is_err(), "{raw:?}");
        }
        // A JSON *array* is not an object, so it falls through to the plain
        // branch and is shown as-is.
        assert_eq!(response_to_output("[]", "en2fa").expect("array"), "[]");
    }

    /// The ZWNJ and the isolates survive the whole response path.
    #[test]
    fn zwnj_and_isolates_survive_response_to_output() {
        let raw = json!({"body_text": "کتابها و می‌کند و Aus meinem Leben"});
        let out = response_to_output(&raw.to_string(), "en2fa").expect("parses");
        assert!(out.contains(&format!("کتاب{Z}ها")), "{out:?}");
        assert!(out.contains(&format!("می{Z}کند")), "{out:?}");
        assert!(
            out.contains(&format!("{FSI}Aus meinem Leben{PDI}")),
            "{out:?}"
        );
        // And the pass is idempotent.
        let again = response_to_output(&out, "en2fa").expect("parses");
        assert_eq!(again, out);
    }

    #[test]
    fn response_text_trims_and_rejects_blanks() {
        let reply = FakeReply {
            text: Some("  hi  "),
            finish: None,
        };
        assert_eq!(response_text(&reply).as_deref(), Some("hi"));
        let blank = FakeReply {
            text: Some("   "),
            finish: None,
        };
        assert_eq!(response_text(&blank), None);
        let missing = FakeReply {
            text: None,
            finish: None,
        };
        assert_eq!(response_text(&missing), None);
    }

    #[test]
    fn finish_reason_name_reports_the_reason() {
        let stop = FakeReply {
            text: None,
            finish: Some("STOP"),
        };
        assert_eq!(finish_reason_name(&stop).as_deref(), Some("STOP"));
        let none = FakeReply {
            text: None,
            finish: None,
        };
        assert_eq!(finish_reason_name(&none), None);
    }
}
