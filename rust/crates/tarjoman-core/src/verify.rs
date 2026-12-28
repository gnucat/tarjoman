//! Deterministic translation verification — cheap checks, no model call.
//!
//! Ports `_FA_DIGIT_MAP`, `_numbers_multiset`, `_footnote_markers`,
//! `verify_translation`, `_correction_score`, `pop_fallback_notice` and
//! `quality_mode_of` from `kaman_core.py` (L5780–5869).
//!
//! "Suspicious" here means one of six measurable defects: the multiset of
//! numbers differs, a footnote marker went missing, the `## ` heading count
//! differs, the paragraph count drifted, the length ratio is out of band, or
//! (for a Persian target) a soft hyphen / ZWJ survived instead of a ZWNJ.
//! Nothing in this module decides whether a translation is *wrong* — it
//! produces the `issues` list [`crate::directions::build_qc_prompt`] quotes and
//! that [`crate::qc::review_pass`] uses as an acceptance gate.
//!
//! Three porting notes:
//!
//! 1. **Digit normalisation goes both ways.** [`FA_DIGIT_MAP`] maps Persian
//!    *and* Arabic-Indic digits to ASCII (Python's `_FA_DIGIT_MAP` covers both,
//!    despite its name), while [`to_persian_digits`] maps ASCII to Persian
//!    only. That asymmetry is deliberate: number comparison must be fair
//!    whichever script the model used, but `polish_persian` only ever rewrites
//!    Western digits.
//! 2. **`1939.94` is a year plus a glued footnote marker, not a decimal.**
//!    [`numbers_multiset`] splits it into `["1939", "94"]` when the whole part
//!    is at least four characters. That is what lets verification accept
//!    `1939.۹۴` as a faithful rendering of `1939.[^94]`, while `3.14` stays one
//!    number.
//! 3. **`regex` has no look-around and `$` is the absolute end of the
//!    haystack.** Both constraints shape [`footnote_markers`], which is
//!    hand-rolled with a character cursor instead of five Python patterns.
//!
//! [`pop_fallback_notice`] takes a closure rather than an engine because Rust
//! has no attribute to write onto a field: the caller owns whatever object
//! holds the notice and hands over a take-style accessor.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::LazyLock;

use regex::Regex;

use crate::types::QualityMode;

// ---------------------------------------------------------------------------
// Digit normalisation
// ---------------------------------------------------------------------------

/// Persian (۰-۹) and Arabic-Indic (٠-٩) digits mapped to ASCII — Python's
/// `_FA_DIGIT_MAP`.
///
/// The name says "FA" but the table covers both scripts, which is exactly why
/// number comparison survives a model mixing `۱۹۳۹` with `١٩٩٨`.
///
/// [`map_digit`] implements the same mapping arithmetically (a two-range check
/// beats a 20-entry linear scan per character); `digit_table_matches_the_mapper`
/// is the test that keeps the two from drifting apart.
pub static FA_DIGIT_MAP: [(char, char); 20] = [
    ('۰', '0'),
    ('۱', '1'),
    ('۲', '2'),
    ('۳', '3'),
    ('۴', '4'),
    ('۵', '5'),
    ('۶', '6'),
    ('۷', '7'),
    ('۸', '8'),
    ('۹', '9'),
    ('٠', '0'),
    ('١', '1'),
    ('٢', '2'),
    ('٣', '3'),
    ('٤', '4'),
    ('٥', '5'),
    ('٦', '6'),
    ('٧', '7'),
    ('٨', '8'),
    ('٩', '9'),
];

/// Persian ۰-۹ is U+06F0..U+06F9 and Arabic-Indic ٠-٩ is U+0660..U+0669, so a
/// fixed-size lookup table cannot hold them; arithmetic on the code point is
/// the cheaper mapping and is what Python's `str.translate` amounts to.
fn map_digit(c: char) -> char {
    if ('۰'..='۹').contains(&c) {
        char::from_u32(c as u32 - 0x06F0 + 0x30).unwrap_or(c)
    } else if ('٠'..='٩').contains(&c) {
        char::from_u32(c as u32 - 0x0660 + 0x30).unwrap_or(c)
    } else {
        c
    }
}

/// Map every Persian/Arabic-Indic digit in `text` to its ASCII equivalent —
/// [`FA_DIGIT_MAP`].
///
/// Returns an owned `String` because the result can be shorter than the input
/// is longer (a 2-byte Persian digit becomes a 1-byte ASCII digit).
pub fn fa_digit_map(text: &str) -> String {
    text.chars().map(map_digit).collect()
}

/// Map every ASCII digit in `text` to a Persian digit — Python's `_FA_DIGITS`,
/// the reverse direction used by `polish_persian`.
///
/// One-way on purpose: Arabic-Indic digits are left alone, because
/// `polish_persian` only ever rewrites Western digits.
pub fn to_persian_digits(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii_digit() {
                char::from_u32(c as u32 - 0x30 + 0x06F0).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// Map every Persian digit in `text` to an ASCII digit.
pub fn persian_to_ascii_digits(text: &str) -> String {
    text.chars()
        .map(|c| {
            if ('۰'..='۹').contains(&c) {
                char::from_u32(c as u32 - 0x06F0 + 0x30).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// True for any decimal digit — Python's `\d` in a Unicode pattern, which
/// covers ASCII, Arabic-Indic and Persian alike.
fn is_digit(c: char) -> bool {
    c.is_numeric()
}

// ---------------------------------------------------------------------------
// Multisets
// ---------------------------------------------------------------------------

/// A `collections.Counter`: key → count, in key order.
///
/// Python's counters were ordered by insertion and then `sorted()` before
/// display; `BTreeMap` gives the sorted order directly, so
/// `sorted(counter.elements())` becomes a plain iteration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Counter {
    entries: BTreeMap<String, usize>,
}

impl Counter {
    /// An empty counter.
    pub fn new() -> Self {
        Counter::default()
    }

    /// Add `n` occurrences of `key`.
    pub fn add(&mut self, key: impl Into<String>, n: usize) {
        *self.entries.entry(key.into()).or_insert(0) += n;
    }

    /// Number of occurrences of `key`.
    pub fn get(&self, key: &str) -> usize {
        self.entries.get(key).copied().unwrap_or(0)
    }

    /// True when nothing is present.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// True when anything is present.
    pub fn non_empty(&self) -> bool {
        !self.entries.is_empty()
    }

    /// Number of distinct keys — `len(counter)`.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The distinct keys, in sorted order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// `self - other`, truncated at zero.
    ///
    /// Python's `Counter - Counter` keeps *negative* counts, and the truth test
    /// used by `verify_translation` (`if src_fn - out_fn`) is then satisfied by
    /// any nonzero entry — including a surplus in `other`. Truncating at zero
    /// instead gives the same answer for the "is something missing?" question,
    /// which is the only one asked.
    pub fn difference(&self, other: &Counter) -> Counter {
        let mut out = Counter::new();
        for (k, v) in &self.entries {
            let delta = *v as isize - other.get(k) as isize;
            if delta > 0 {
                out.add(k.clone(), delta as usize);
            }
        }
        out
    }

    /// `counter.elements()` — each key repeated `count` times, sorted by key.
    pub fn sorted_elements(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (k, v) in &self.entries {
            for _ in 0..*v {
                out.push(k.clone());
            }
        }
        out
    }
}

/// Every number in `text`, digit-script-normalised, as a count map.
///
/// A token containing `.` or `,` is split into `(whole, frac)` when the whole
/// part is at least four characters: `1939.94` is then the year `1939` plus a
/// glued footnote marker `94`, not a decimal. Short decimals such as `3.14`
/// stay whole, so `ratio 3.14` never looks like two numbers.
pub fn numbers_multiset(text: &str) -> Counter {
    let cs: Vec<char> = text.chars().map(map_digit).collect();
    let mut numbers: Vec<String> = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        if !is_digit(cs[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < cs.len() && is_digit(cs[i]) {
            i += 1;
        }
        let mut token = cs[start..i].iter().collect::<String>();
        // Optional `[.,]\d+` suffix — the regex only consumes it when at least
        // one digit follows the separator.
        if i < cs.len() && (cs[i] == '.' || cs[i] == ',') && i + 1 < cs.len() && is_digit(cs[i + 1])
        {
            let sep = cs[i];
            let mut j = i + 1;
            while j < cs.len() && is_digit(cs[j]) {
                j += 1;
            }
            token.push(sep);
            token.extend(cs[i + 1..j].iter());
            i = j;
        }
        if let Some(pos) = token.find(['.', ',']) {
            let whole = &token[..pos];
            let frac = &token[pos + 1..];
            if whole.chars().count() >= 4 {
                numbers.push(whole.to_string());
                numbers.push(frac.to_string());
                continue;
            }
        }
        numbers.push(token);
    }
    let mut counter = Counter::new();
    for n in numbers {
        counter.add(n, 1);
    }
    counter
}

/// Footnote markers in `text`, as a count map.
///
/// The explicit `[^46]` form and the *glued* forms a Persian target produces
/// are counted together, because a mixed output (`[^46]` beside a Persian
/// `۴۲`) otherwise hides half the markers. The four glued shapes mirror
/// Python's four patterns:
///
/// - `[.!؟…»"] <1-3 digits>` at a space/newline/EOS boundary;
/// - `، <1-3 digits>` at the same boundary (a Persian comma marker);
/// - `<1-3 digits>. ` starting a line (a leading note number).
pub fn footnote_markers(text: &str) -> Counter {
    let mut markers: Vec<String> = Vec::new();

    // \[\^(\d{1,3})\] — explicit markers. Counted from the raw text, since
    // `[^` and `]` are ASCII and the digits normalise later anyway.
    let cs: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        if cs[i] == '[' && i + 1 < cs.len() && cs[i + 1] == '^' {
            let mut j = i + 2;
            while j < cs.len() && is_digit(cs[j]) && j - (i + 2) < 3 {
                j += 1;
            }
            if j > i + 2 && j < cs.len() && cs[j] == ']' {
                markers.push(cs[i + 2..j].iter().collect());
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }

    let t: Vec<char> = text.chars().map(map_digit).collect();
    let n = t.len();
    let at_end = |k: usize| k >= n;

    // (?<=[.!؟…»"])\s*(\d{1,3})(?=[\s\n]|$) and ،\s*(\d{1,3}) same lookahead.
    let mut k = 0;
    while k < n {
        let opener = matches!(t[k], '.' | '!' | '؟' | '»' | '"' | '”' | '،');
        if !opener {
            k += 1;
            continue;
        }
        // `\s*` after the opener.
        let mut p = k + 1;
        while p < n && t[p].is_whitespace() {
            p += 1;
        }
        let start = p;
        while p < n && is_digit(t[p]) && p - start < 3 {
            p += 1;
        }
        if p == start {
            k += 1;
            continue;
        }
        // (?=[\s\n]|$) — whitespace or end of text, nothing else.
        if p < n && !t[p].is_whitespace() {
            k += 1;
            continue;
        }
        markers.push(t[start..p].iter().collect());
        k = p;
    }

    // (?m)^\s*(\d{1,3})\.(?=\s) — a note number starting a line. `regex`'s `$`
    // is the absolute end even in multiline mode, so the `(?=[\s\n]|$)` tail is
    // split by hand: whitespace matches, end-of-haystack does too.
    let mut line_start = 0;
    while line_start <= n {
        let mut p = line_start;
        while p < n && t[p].is_whitespace() {
            p += 1;
        }
        let start = p;
        while p < n && is_digit(t[p]) && p - start < 3 {
            p += 1;
        }
        if p > start && p < n && t[p] == '.' {
            let after = p + 1;
            if at_end(after) || t[after].is_whitespace() {
                markers.push(t[start..p].iter().collect());
            }
        }
        match t[line_start..].iter().position(|&c| c == '\n') {
            Some(pos) => line_start += pos + 1,
            None => break,
        }
    }

    let mut counter = Counter::new();
    for m in markers {
        counter.add(m, 1);
    }
    counter
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

static PARAGRAPH_SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n\s*\n").unwrap());

/// Non-empty paragraphs — `len([p for p in re.split(r"\n\s*\n", t) if p.strip()])`.
pub fn paragraph_count(text: &str) -> usize {
    PARAGRAPH_SPLIT_RE
        .split(text)
        .filter(|p| !p.trim().is_empty())
        .count()
}

/// Lines beginning with `## ` — `re.findall(r"^##\s", text, re.MULTILINE)`.
pub fn heading_count(text: &str) -> usize {
    let cs: Vec<char> = text.chars().collect();
    let mut count = 0;
    let mut at_line_start = true;
    let mut i = 0;
    while i < cs.len() {
        if at_line_start && cs[i] == '#' && cs.get(i + 1) == Some(&'#') {
            // `\s` — any whitespace, including a trailing tab.
            if cs.get(i + 2).is_some_and(|c| c.is_whitespace()) {
                count += 1;
            }
        }
        at_line_start = cs[i] == '\n';
        i += 1;
    }
    count
}

/// The deterministic `issues` list for a translation.
///
/// Every entry is a human-readable line in the same order and wording as
/// Python's, because [`crate::directions::build_qc_prompt`] joins them into the
/// "AUTOMATIC CHECKS" block the reviewer reads.
///
/// Length is measured in **characters**, never bytes: a Persian translation is
/// normally longer in UTF-8 bytes than the English it came from, so a byte
/// count would flag faithful output as an addition.
pub fn verify_translation(source: &str, translation: &str, direction: &str) -> Vec<String> {
    let mut issues: Vec<String> = Vec::new();

    let src_nums = numbers_multiset(source);
    let out_nums = numbers_multiset(translation);

    let missing = src_nums.difference(&out_nums);
    if missing.non_empty() {
        let shown: Vec<String> = missing.sorted_elements().into_iter().take(12).collect();
        issues.push(format!(
            "numbers missing in translation: {}",
            shown.join(", ")
        ));
    }
    let extra = out_nums.difference(&src_nums);
    if extra.non_empty() {
        let shown: Vec<String> = extra.sorted_elements().into_iter().take(12).collect();
        issues.push(format!(
            "numbers added in translation: {}",
            shown.join(", ")
        ));
    }

    let src_fn = footnote_markers(source);
    let out_fn = footnote_markers(translation);
    if src_fn.non_empty() {
        let missing_fn = src_fn.difference(&out_fn);
        if missing_fn.non_empty() {
            issues.push(format!(
                "footnote markers missing: {}",
                missing_fn.sorted_elements().join(", ")
            ));
        }
    }

    let src_heads = heading_count(source);
    let out_heads = heading_count(translation);
    if src_heads != out_heads {
        issues.push(format!(
            "heading count differs: source {src_heads}, translation {out_heads}"
        ));
    }

    let src_paras = paragraph_count(source);
    let out_paras = paragraph_count(translation);
    if src_paras >= 3 && out_paras.abs_diff(src_paras) > (src_paras / 3).max(1) {
        issues.push(format!(
            "paragraph count differs: source {src_paras}, translation {out_paras}"
        ));
    }

    if !source.is_empty() && !translation.is_empty() {
        let src_len = source.chars().count().max(1);
        let ratio = translation.chars().count() as f64 / src_len as f64;
        if ratio < 0.45 {
            issues.push(format!(
                "translation suspiciously short (ratio {ratio:.2}) — possible omission"
            ));
        } else if ratio > 1.9 {
            issues.push(format!(
                "translation suspiciously long (ratio {ratio:.2}) — possible addition"
            ));
        }
    }

    if direction.ends_with("2fa") {
        if translation.contains('\u{00AD}') {
            issues.push("soft hyphen instead of ZWNJ remains".to_string());
        }
        if translation.contains('\u{200D}') {
            issues.push("ZWJ instead of ZWNJ remains".to_string());
        }
    }

    issues
}

/// Number of [`verify_translation`] issues — Python's `_correction_score`.
///
/// Lower is better: the review passes keep whichever of draft and correction
/// scores less.
pub fn correction_score(source: &str, translation: &str, direction: &str) -> usize {
    verify_translation(source, translation, direction).len()
}

// ---------------------------------------------------------------------------
// Fallback notice
// ---------------------------------------------------------------------------

/// How many notices have been popped so far — documents the "read once"
/// contract for tests. Python's engine simply nulled the field.
static FALLBACK_NOTICES_POPPED: AtomicUsize = AtomicUsize::new(0);

/// Read the engine's fallback notice once, then clear it.
///
/// Python did `notice = engine.fallback_notice; engine.fallback_notice = ""`,
/// which needs a writable field. `read_and_clear` is the closure the caller
/// builds over that field:
///
/// ```
/// use tarjoman_core::verify::pop_fallback_notice;
/// let mut notice = "مدل جایگزین استفاده شد".to_string();
/// let mut read = || std::mem::take(&mut notice);
/// assert_eq!(pop_fallback_notice(&mut read), "مدل جایگزین استفاده شد");
/// assert_eq!(pop_fallback_notice(&mut read), "");
/// ```
pub fn pop_fallback_notice(read_and_clear: &mut dyn FnMut() -> String) -> String {
    FALLBACK_NOTICES_POPPED.fetch_add(1, Ordering::Relaxed);
    read_and_clear()
}

/// How many notices [`pop_fallback_notice`] has handed out.
pub fn fallback_notices_popped() -> usize {
    FALLBACK_NOTICES_POPPED.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// Quality mode
// ---------------------------------------------------------------------------

/// Python's `quality_mode_of`: an unrecognised or empty value falls back to
/// `max`, so a user's explicit choice is never rewritten.
///
/// Mirrors [`QualityMode::parse_lenient`]; this free function exists so the
/// port reads like the Python call site.
pub fn quality_mode_of(cfg_quality: Option<&str>) -> QualityMode {
    match cfg_quality {
        Some(v) => QualityMode::parse_lenient(v),
        None => QualityMode::Max,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ports `test_verify_translation_omission_addition`
    /// (`tests/test_quality_350.py`).
    #[test]
    fn faithful_translation_has_no_issues() {
        let source = "## Head\n\nText in 1939.[^94] Ratio 3.14 here.\n\nMore text.";
        let good = "## عنوان\n\nمتن در 1939.۹۴ نسبت 3.14 است.\n\nمتن بیشتر.";
        assert_eq!(
            verify_translation(source, good, "en2fa"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn omission_heading_and_footnote_are_reported() {
        let source = "## Head\n\nText in 1939.[^94] Ratio 3.14 here.\n\nMore text.";
        let bad = "متن بدون عدد و عنوان";
        let issues = verify_translation(source, bad, "en2fa");
        assert!(
            issues.iter().any(|i| i.contains("numbers missing")),
            "{issues:?}"
        );
        assert!(issues.iter().any(|i| i.contains("footnote")), "{issues:?}");
        assert!(issues.iter().any(|i| i.contains("heading")), "{issues:?}");
    }

    #[test]
    fn added_numbers_are_reported() {
        let source = "## Head\n\nText in 1939.[^94] Ratio 3.14 here.\n\nMore text.";
        let good = "## عنوان\n\nمتن در 1939.۹۴ نسبت 3.14 است.\n\nمتن بیشتر.";
        let grown = format!("{good} سال 2050 اضافه شد.");
        assert!(
            verify_translation(source, &grown, "en2fa")
                .iter()
                .any(|i| i.contains("numbers added")),
            "expected a 'numbers added' issue"
        );
    }

    /// `1939.94` is a year plus a glued marker; `3.14` is a decimal.
    #[test]
    fn year_plus_marker_is_not_a_decimal() {
        let ys = numbers_multiset("1939.94");
        assert_eq!(ys.get("1939"), 1, "{ys:?}");
        assert_eq!(ys.get("94"), 1, "{ys:?}");
        assert_eq!(ys.get("1939.94"), 0, "{ys:?}");

        let d = numbers_multiset("3.14");
        assert_eq!(d.get("3.14"), 1, "{d:?}");
    }

    /// Persian and Arabic-Indic digits must compare equal to ASCII ones — this
    /// is what makes `1939.۹۴` count as a rendering of `1939.94`.
    #[test]
    fn digit_scripts_compare_equal() {
        assert_eq!(numbers_multiset("۱۸۴۴"), numbers_multiset("1844"));
        assert_eq!(numbers_multiset("١٩٩٨"), numbers_multiset("1998"));
        // `_FA_DIGIT_MAP` covers both scripts despite the name.
        assert_eq!(fa_digit_map("۰۱٩"), "019");
        // The reverse direction is one-way: Persian only.
        assert_eq!(to_persian_digits("1998"), "۱۹۹۸");
        assert_eq!(persian_to_ascii_digits("۱۹۹۸"), "1998");
    }

    /// The exported table and the arithmetic mapper must agree, or the module
    /// doc's claim about `_FA_DIGIT_MAP` is a lie.
    #[test]
    fn digit_table_matches_the_mapper() {
        for (from, to) in FA_DIGIT_MAP {
            assert_eq!(map_digit(from), to, "{from:?} should map to {to:?}");
            assert_eq!(fa_digit_map(&from.to_string()), to.to_string());
        }
        // Neither script's digits are mapped by the *reverse* direction.
        assert_eq!(to_persian_digits("٠"), "٠");
        // A non-digit is left untouched by both — including the ZWNJ and the
        // two isolates, which must survive the digit pass.
        for c in ['ا', '0', '.', '\u{200C}', '\u{2068}', '\u{2069}'] {
            assert_eq!(map_digit(c), c);
            assert_eq!(fa_digit_map(&c.to_string()), c.to_string());
        }
        // Exactly 20 entries: 10 Persian + 10 Arabic-Indic, no duplicates.
        assert_eq!(FA_DIGIT_MAP.len(), 20);
        let mut keys: Vec<char> = FA_DIGIT_MAP.iter().map(|(k, _)| *k).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), 20);
    }

    /// Ports the mixed-marker assertion in `test_stage3_measured_fixes`.
    #[test]
    fn mixed_marker_forms_are_both_counted() {
        let m = footnote_markers("متن.»۴۲ و [^47]");
        assert_eq!(m.get("42"), 1, "{m:?}");
        assert_eq!(m.get("47"), 1, "{m:?}");
    }

    #[test]
    fn all_four_marker_shapes_are_counted() {
        // `.»۴۲` — after sentence punctuation
        assert_eq!(footnote_markers("a.»۴۲").get("42"), 1);
        // `»،۴۵` — after a Persian comma
        assert_eq!(footnote_markers("«نقل»،۴۵").get("45"), 1);
        // `۲. متن` — a leading note number on its own line
        assert_eq!(footnote_markers("前言\n۲. متن").get("2"), 1);
        // A digit not at a boundary is not a marker.
        assert_eq!(footnote_markers("year 1939 here").len(), 0);
    }

    #[test]
    fn correction_score_is_the_issue_count() {
        let source = "## Head\n\nText in 1939.[^94] and more words here.";
        let good = "## عنوان\n\nمتن در 1939.۹۴ و واژه‌های بیشتر.";
        assert_eq!(correction_score(source, good, "en2fa"), 0);
        assert!(correction_score(source, "بدون هیچ چیز", "en2fa") > 0);
    }

    /// Soft hyphen and ZWJ are reported for a Persian target only.
    #[test]
    fn persian_target_reports_non_zwnj_separators() {
        let issues = verify_translation("x", "کتاب\u{00AD}ها", "en2fa");
        assert!(
            issues.iter().any(|i| i.contains("soft hyphen")),
            "{issues:?}"
        );
        let issues = verify_translation("x", "کتاب\u{200D}ها", "en2fa");
        assert!(issues.iter().any(|i| i.contains("ZWJ")), "{issues:?}");
        assert!(!verify_translation("x", "book\u{00AD}s", "fa2en")
            .iter()
            .any(|i| i.contains("soft hyphen")));
    }

    /// The ZWNJ must survive every normalisation here, and must not glue two
    /// numbers into one.
    #[test]
    fn zwnj_survives_normalisation() {
        let zwnj = '\u{200C}';
        let text = format!("می{zwnj}کند ۱۹۳۹");
        assert_eq!(numbers_multiset(&text).get("1939"), 1);
        assert!(fa_digit_map(&text).contains(zwnj));
        assert!(to_persian_digits(&text).contains(zwnj));
        // `regex`'s `\d+` scans past the ZWNJ, so `1\u{200C}2` reads as two
        // numbers — matching Python exactly. Pinning it so a future "smarter"
        // digit scanner does not silently change every ratio in this file.
        assert_eq!(numbers_multiset(&format!("1{zwnj}2")).len(), 2);
        assert_eq!(numbers_multiset(&format!("1{zwnj}2")).get("1"), 1);
        assert_eq!(numbers_multiset(&format!("1{zwnj}2")).get("2"), 1);
        // Footnote markers likewise: the ZWNJ does not glue a marker to a word.
        assert!(footnote_markers(&format!("متن.»{zwnj}۴۲")).get("42") == 0);
    }

    #[test]
    fn quality_mode_of_falls_back_to_max() {
        assert_eq!(quality_mode_of(None), QualityMode::Max);
        assert_eq!(quality_mode_of(Some("")), QualityMode::Max);
        assert_eq!(quality_mode_of(Some("MAX")), QualityMode::Max);
        assert_eq!(quality_mode_of(Some("fast")), QualityMode::Fast);
        assert_eq!(quality_mode_of(Some("nonsense")), QualityMode::Max);
    }

    #[test]
    fn pop_fallback_notice_reads_once() {
        let mut notice = "مدل جایگزین استفاده شد".to_string();
        let mut read = || std::mem::take(&mut notice);
        assert_eq!(pop_fallback_notice(&mut read), "مدل جایگزین استفاده شد");
        assert_eq!(pop_fallback_notice(&mut read), "");
    }

    #[test]
    fn heading_and_paragraph_counts_use_chars() {
        assert_eq!(heading_count("## a\n## b\nx"), 2);
        assert_eq!(heading_count("### b\nx"), 0);
        let text = "یک.\n\nدو.\n\nسه.";
        assert_eq!(paragraph_count(text), 3);
        // Persian bytes are nearly double the char count — every ratio in this
        // module divides character counts, never `.len()`.
        assert!(text.len() > text.chars().count());
    }

    #[test]
    fn paragraph_count_ignores_blank_paragraphs() {
        assert_eq!(paragraph_count("a\n\n\n\nb"), 2);
        assert_eq!(paragraph_count(""), 0);
        assert_eq!(paragraph_count("  \n\n  "), 0);
    }
}
