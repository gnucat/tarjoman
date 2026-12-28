//! The book-wide rolling context.
//!
//! Port of `build_book_context` (`kaman_core.py` L5652–5688) together with
//! the structure cleaning it leans on (`clean_structure`, L5640–5649) and the
//! two fragment regexes it filters with (`_ENDNOTE_FRAGMENT_RE` L5587,
//! `_NAV_LINK_RE` L4695).
//!
//! The point of this module: a per-page translation prompt only sees one
//! chunk of one page, so the model re-invents a title, a glossary entry and
//! a transliteration on every page. [`BookContext`] collects everything the
//! *book* knows — metadata title/author, the PDF table of contents, the
//! current chapter, cleaned headings, a glossary and proper names — and the
//! caller folds it into the prompt via
//! [`directions::build_prompt`]'s `rich_context` argument (the app does that
//! through `glossary_prompt_block`).
//!
//! ## Porting notes
//!
//! - **The order of composition is Python's order, and it matters.**
//!   Document metadata first, then EPUB-native metadata and headings
//!   (*falling back to* — `ctx["title"] = ctx["title"] or native["title"]`),
//!   then the stored `structure`, whose headings also only fill an empty
//!   slot while `labels` / `summary` / `glossary` / `names` are
//!   overwritten. Reordering these changes which source wins.
//! - **`clean_structure_items` is a filter, not a transform.** Python drops
//!   endnote fragments, nav links ("Back to text"), comma-heavy or
//!   trailing-punctuation items, out-of-range lengths (3..=90 **characters**,
//!   so Persian titles survive) and near-duplicates of a known TOC title.
//!   The 0.6 word-overlap "similar but not equal" rule is kept: it is what
//!   removes `Faith of the Frontless`-style corruption.
//! - Python's `len(text)` on a `str` is a character count, matched here with
//!   `.chars().count()`.
//! - **`doc` is a [`BookSource`], not a concrete PDF type**, so this module
//!   does not depend on `extract`/`mupdf`. The GUI passes its document; a
//!   test passes a stub.
//! - `notes` is EPUB-specific (link-block annotations from
//!   `extract_epub_native`). It is carried through as
//!   [`BookContext::notes`] but nothing in this crate populates it yet, so
//!   it stays empty for PDFs — see the module-level note on
//!   [`BookSource::epub_native`].
//! - The `labels` / `summary` / `glossary` / `names` keys Python adds to the
//!   dict *only inside* the `if structure:` branch are always present here
//!   (empty by default). Python's `ctx.get("labels")` would return `None`
//!   outside that branch; callers treat `None` and `[]` alike, so an empty
//!   value is the faithful stand-in and saves every call site a check.

use std::collections::BTreeSet;
use std::collections::HashMap;
use std::path::Path;

use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

// ---------------------------------------------------------------------------
// Book source — what the caller knows about the document itself
// ---------------------------------------------------------------------------

/// What the document can tell us about itself, beyond the stored structure.
///
/// This is the `doc` argument of Python's `build_book_context`, narrowed to
/// the three things that function actually uses: `doc.metadata`,
/// `doc.get_toc()` and (via the file path) `extract_epub_native`. Keeping it
/// a trait means `context.rs` does not depend on `extract/`'s concrete
/// `Document`, and tests can pass a stub.
///
/// All methods default to "nothing known", so an implementor only overrides
/// what its format supports.
pub trait BookSource {
    /// `doc.metadata.get("title")` — the PDF/EPUB metadata title.
    fn meta_title(&self) -> Option<&str> {
        None
    }

    /// `doc.metadata.get("author")`.
    fn meta_author(&self) -> Option<&str> {
        None
    }

    /// `doc.get_toc()` — `[(level, title, page), ...]` in reading order,
    /// where `page` is 1-based, matching PyMuPDF.
    fn toc(&self) -> Option<Vec<TocEntry>> {
        None
    }

    /// The native EPUB structure (`extract_epub_native`), when the source
    /// file is an EPUB whose XHTML blocks could be read.
    ///
    /// Nothing in this crate parses EPUB yet, so every implementation
    /// returns `None` today; the plumbing is here so the composition order
    /// is complete and the app can wire its own reader in without touching
    /// this module.
    fn epub_native(&self) -> Option<EpubNative> {
        None
    }
}

/// A no-impl [`BookSource`] — an open book with no readable metadata.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoSource;

impl BookSource for NoSource {}

/// One table-of-contents / bookmark entry: PyMuPDF's `(level, title, page)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TocEntry {
    /// Heading level (1-based). Python keeps it but never reads it beyond
    /// the `len(t) >= 2` guard, so it is carried for fidelity.
    pub level: i64,
    /// Entry title, already stripped.
    pub title: String,
    /// 1-based target page.
    pub page: i64,
}

impl TocEntry {
    /// Build an entry, matching Python's `str(t[1]).strip()`.
    pub fn new(level: i64, title: &str, page: i64) -> Self {
        TocEntry {
            level,
            title: title.trim().to_string(),
            page,
        }
    }
}

/// The native EPUB structure, mirroring `extract_epub_native`'s return dict.
///
/// Only the fields `build_book_context` consumes are modelled.
#[derive(Debug, Clone, Default)]
pub struct EpubNative {
    /// `<dc:title>` from the OPF.
    pub title: String,
    /// `<dc:creator>` from the OPF.
    pub author: String,
    /// TOC labels collected from the nav/spine documents.
    pub toc: Vec<String>,
    /// Heading texts from the XHTML blocks.
    pub headings: Vec<String>,
    /// Link-block annotations (`kind -> text` in Python).
    pub notes: HashMap<String, String>,
}

// ---------------------------------------------------------------------------
// The context itself
// ---------------------------------------------------------------------------

/// Everything the book knows, as one prompt fragment.
///
/// Field-for-field the dict Python returns. Note the asymmetric fill rules:
/// `title`, `author`, `toc` and `headings` are *first-wins* (an earlier
/// source that already filled them is not overwritten), while `labels`,
/// `summary`, `glossary` and `names` are *last-wins* from `structure`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BookContext {
    /// Book title, from metadata or the EPUB OPF. Empty when unknown.
    pub title: String,
    /// Book author, likewise.
    pub author: String,
    /// Table of contents / bookmark titles, in document order.
    pub toc: Vec<String>,
    /// Cleaned section headings (see [`clean_structure_items`]).
    pub headings: Vec<String>,
    /// The chapter the current page falls in — the last TOC entry whose page
    /// is `<= page_number + 1`. Empty when the TOC is missing or the page
    /// precedes it.
    pub chapter: String,
    /// Front-matter labels from the structure (`labels`).
    pub labels: Vec<String>,
    /// AI-written book summary (`ai_summary`).
    pub summary: String,
    /// Glossary source/target pairs from the structure.
    pub glossary: Vec<Value>,
    /// Proper names and their preferred transliterations.
    pub names: Vec<String>,
    /// EPUB link-block notes. Always empty until an EPUB reader lands.
    pub notes: HashMap<String, String>,
}

impl BookContext {
    /// Python's `ctx` literal: every field empty.
    pub fn new() -> Self {
        Self::default()
    }

    /// True when the context carries nothing at all — the caller can skip
    /// the "BOOK CONTEXT" prompt block entirely instead of sending an empty
    /// one.
    pub fn is_empty(&self) -> bool {
        self.title.is_empty()
            && self.author.is_empty()
            && self.toc.is_empty()
            && self.headings.is_empty()
            && self.chapter.is_empty()
            && self.labels.is_empty()
            && self.summary.is_empty()
            && self.glossary.is_empty()
            && self.names.is_empty()
    }

    /// The prompt lines Python's `glossary_prompt_block` would emit from
    /// this context, for the chapter and the glossary/names it holds.
    ///
    /// The app composes the full block from the *structure* plus this
    /// context (see `_rich_context` in `translator_app_v3.py`), preferring
    /// the structure's glossary/names and falling back to these; that
    /// precedence is the caller's, so this method takes no arguments and
    /// simply reports what the context knows. It exists so a caller that has
    /// nothing but a [`BookContext`] still gets a usable prompt fragment.
    pub fn prompt_block(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if !self.chapter.is_empty() {
            parts.push(format!("- Current chapter/section: {}", self.chapter));
        }
        if !self.summary.is_empty() {
            parts.push(format!("- Book summary: {}", self.summary));
        }
        let pairs = glossary_pairs(&self.glossary);
        if !pairs.is_empty() {
            let joined: Vec<&str> = pairs.iter().take(60).map(String::as_str).collect();
            parts.push(format!(
                "- Glossary (use EXACTLY these equivalents): {}",
                joined.join("; ")
            ));
        }
        let names: Vec<&str> = self
            .names
            .iter()
            .map(|n| n.as_str())
            .filter(|n| !n.trim().is_empty())
            .map(str::trim)
            .collect();
        if !names.is_empty() {
            let joined: Vec<&str> = names.iter().take(40).copied().collect();
            parts.push(format!(
                "- Proper names (one transliteration, every time): {}",
                joined.join("; ")
            ));
        }
        parts.join("\n")
    }
}

/// Glossary items as `source = target` pairs, accepting both shapes Python
/// accepts: a `{"source", "target"}` object and a 2-element array.
fn glossary_pairs(items: &[Value]) -> Vec<String> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Value::Object(map) => {
                let source = map.get("source").and_then(Value::as_str);
                let target = map.get("target").and_then(Value::as_str);
                if let (Some(s), Some(t)) = (source, target) {
                    if !s.is_empty() && !t.is_empty() {
                        out.push(format!("{s} = {t}"));
                    }
                }
            }
            Value::Array(pair) if pair.len() == 2 => {
                if let (Some(s), Some(t)) = (pair[0].as_str(), pair[1].as_str()) {
                    out.push(format!("{s} = {t}"));
                }
            }
            _ => {}
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Structure cleaning
// ---------------------------------------------------------------------------

/// Endnote / running-head fragments that leaked into the structure block.
/// Python `_ENDNOTE_FRAGMENT_RE` (L5587), `re.IGNORECASE`.
static ENDNOTE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\d{1,3}\s+(?:[A-Z]\.\s*)?[A-Z][\w.]+,|pp\.\s*\d|\(.*\b(?:1[5-9]|20)\d{2}\b.*\)|press|university|ibid",
    )
    .expect("valid endnote regex")
});

/// EPUB navigation links ("Back to text") that are not headings.
/// Python `_NAV_LINK_RE` (L4695), `re.IGNORECASE`.
static NAV_LINK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:back to text|return to text|back to note|return to note|back to content|jump back)\b\.?",
    )
    .expect("valid nav-link regex")
});

/// Latin word characters, for the similarity rule. Python: `[a-z']+`.
static WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z']+").expect("valid word regex"));

/// Collapse whitespace and trim edge punctuation, as Python's
/// `" ".join(str(item or "").split()).strip(" ;,")`.
fn normalise_item(text: &str) -> String {
    let collapsed: Vec<&str> = text.split_whitespace().collect();
    let joined = collapsed.join(" ");
    joined
        .trim_matches(|c| c == ' ' || c == ';' || c == ',')
        .to_string()
}

/// Word set of an item for the similarity test. Python's
/// `set(re.findall(r"[a-z']+", key))` — lowercased Latin words only, so
/// Persian and Arabic headings contribute nothing and skip the rule.
fn word_set(text: &str) -> BTreeSet<String> {
    WORD_RE
        .find_iter(&text.to_lowercase())
        .map(|m| m.as_str().to_string())
        .collect()
}

/// Clean a list of structure headings/labels.
///
/// Drops items that are too short or too long (3..=90 **characters**),
/// endnote fragments, navigation links, comma-heavy or trailing-punctuated
/// items, repeats, and items that are *almost* a known TOC title (word
/// overlap ≥ 0.6 but not an exact match) — the `Faith of the Frontless`
/// corruption this rule exists for. Returns at most `limit` items, in order.
pub fn clean_structure_items(items: &[String], limit: usize, known: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let exact: BTreeSet<String> = known
        .iter()
        .map(|t| normalise_item(t).to_lowercase())
        .collect();

    for item in items {
        let text = normalise_item(item);
        let len = text.chars().count();
        if !(3..=90).contains(&len) {
            continue;
        }
        if ENDNOTE_RE.is_match(&text) {
            continue;
        }
        // Endnote block: a number followed by capitals, and either a comma
        // or an over-long string.
        let numbered = ENDNOTE_NUMBERED_RE.is_match(&text);
        if numbered && (text.contains(',') || len > 45) {
            continue;
        }
        if NAV_LINK_RE.is_match(&text) {
            continue;
        }
        if text.matches(',').count() >= 3 || text.ends_with(['.', ',']) {
            continue;
        }

        let key = text.to_lowercase();
        if seen.contains(&key) {
            continue;
        }

        // Near-duplicate of a known title.
        let words = word_set(&key);
        if !known.is_empty() && !words.is_empty() {
            // Python `break`s as soon as the item *is* a known title, so the
            // similarity rule only ever runs for non-exact matches.
            let similar = !exact.contains(&key)
                && known.iter().any(|title| {
                    let title_key = normalise_item(title).to_lowercase();
                    let title_words = word_set(&title_key);
                    !title_words.is_empty()
                        && key != title_key
                        && words.intersection(&title_words).count() as f64
                            / words.len().max(1) as f64
                            >= 0.6
                });
            if similar {
                continue;
            }
        }

        seen.insert(key);
        out.push(text);
        if out.len() >= limit {
            break;
        }
    }
    out
}

/// The "numbered endnote" sub-pattern Python folds into the same check:
/// `^\d{1,3}\s+[A-Z]`. Split out from `_ENDNOTE_FRAGMENT_RE` only because
/// the two uses differ (`search` vs Python's `re.match`).
static ENDNOTE_NUMBERED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\d{1,3}\s+[A-Z]").expect("valid numbered regex"));

/// Clean a structure dict in place: `headings` and `labels` are filtered
/// against the `toc` (as `known`), and `toc` itself passes through.
///
/// Python's `clean_structure` returns the input unchanged when it is not a
/// dict; [`clean_structure_value`] keeps that behaviour for a `Value`.
pub fn clean_structure(structure: &mut StructureShape) {
    structure.headings = clean_structure_items(&structure.headings, 20, &structure.toc);
    structure.labels = clean_structure_items(&structure.labels, 12, &structure.toc);
}

/// [`clean_structure`] over a raw `serde_json::Value`, tolerating a
/// non-object (Python's `isinstance(structure, dict)` guard): anything else
/// comes back unchanged.
pub fn clean_structure_value(structure: &Value) -> Value {
    let Some(obj) = structure.as_object() else {
        return structure.clone();
    };
    let known: Vec<String> = obj
        .get("toc")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().map(display_string).collect())
        .unwrap_or_default();

    let strings = |key: &str| -> Vec<String> {
        obj.get(key)
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(display_string).collect())
            .unwrap_or_default()
    };

    let mut cleaned = obj.clone();
    cleaned.insert(
        "headings".to_string(),
        Value::Array(
            clean_structure_items(&strings("headings"), 20, &known)
                .into_iter()
                .map(Value::String)
                .collect(),
        ),
    );
    cleaned.insert(
        "labels".to_string(),
        Value::Array(
            clean_structure_items(&strings("labels"), 12, &known)
                .into_iter()
                .map(Value::String)
                .collect(),
        ),
    );
    Value::Object(cleaned)
}

/// The typed view of the structure dict `build_book_context` reads.
///
/// [`BookContext::from_structure`] accepts this; the app stores the structure
/// as a `Value` and can go through [`clean_structure_value`] instead.
#[derive(Debug, Clone, Default)]
pub struct StructureShape {
    /// TOC titles the structure already knows (the `known` set for cleaning).
    pub toc: Vec<String>,
    /// Section headings (`headings`).
    pub headings: Vec<String>,
    /// Front-matter labels (`labels`).
    pub labels: Vec<String>,
    /// AI book summary (`ai_summary`).
    pub ai_summary: String,
    /// Glossary pairs (`glossary`).
    pub glossary: Vec<Value>,
    /// Proper names (`names`).
    pub names: Vec<String>,
}

impl BookContext {
    /// Compose the book-wide context.
    ///
    /// `doc` supplies metadata and the TOC; `source_path` selects the EPUB
    /// native reader; `structure` is the stored/analysed structure;
    /// `page_number` (0-based, like every page number in this crate) picks
    /// the current chapter out of the TOC.
    ///
    /// Composition order — and therefore precedence — is Python's:
    ///
    /// 1. `doc` metadata fills `title` / `author`; the TOC fills `toc`, and
    ///    the last entry whose page is `<= page_number + 1` becomes
    ///    `chapter`.
    /// 2. An EPUB's native metadata fills whichever of `title` / `author` /
    ///    `toc` are still empty, its headings become `headings`, and its
    ///    notes become `notes`.
    /// 3. The structure's headings fill `headings` *only if still empty*;
    ///    its `labels`, `ai_summary`, `glossary` and `names` always win.
    pub fn build<S: BookSource>(
        doc: Option<&S>,
        source_path: Option<&Path>,
        structure: Option<&StructureShape>,
        page_number: Option<i64>,
    ) -> Self {
        let mut ctx = Self::new();

        if let Some(doc) = doc {
            ctx.title = doc.meta_title().unwrap_or_default().trim().to_string();
            ctx.author = doc.meta_author().unwrap_or_default().trim().to_string();
            if let Some(toc) = doc.toc() {
                ctx.toc = toc.iter().map(|e| e.title.clone()).collect();
                if let Some(page) = page_number {
                    for entry in &toc {
                        // `int(entry[2]) <= page_number + 1` — last match wins,
                        // so the *latest* chapter up to this page is kept.
                        if entry.page <= page + 1 {
                            ctx.chapter = entry.title.clone();
                        }
                    }
                }
            }
        }

        // `str(source_path).lower().endswith(".epub")`
        let is_epub = source_path
            .map(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("epub"))
                    .unwrap_or(false)
            })
            .unwrap_or(false);
        if is_epub {
            if let Some(native) = doc.and_then(BookSource::epub_native) {
                if ctx.title.is_empty() {
                    ctx.title = native.title.trim().to_string();
                }
                if ctx.author.is_empty() {
                    ctx.author = native.author.trim().to_string();
                }
                if ctx.toc.is_empty() {
                    ctx.toc = native.toc.clone();
                }
                ctx.headings = clean_structure_items(&native.headings, 30, &[]);
                ctx.notes = native.notes.clone();
            }
        }

        if let Some(structure) = structure {
            let cleaned_headings = clean_structure_items(&structure.headings, 20, &structure.toc);
            if ctx.headings.is_empty() {
                ctx.headings = cleaned_headings;
            }
            ctx.labels = clean_structure_items(&structure.labels, 12, &structure.toc);
            ctx.summary = structure.ai_summary.clone();
            ctx.glossary = structure.glossary.clone();
            ctx.names = structure.names.clone();
        }

        ctx
    }

    /// The same composition, driven by a stored structure `Value` — the shape
    /// [`crate::jobs::JobStore::structure`] hands back.
    ///
    /// A missing or non-object structure is skipped entirely (Python's
    /// `if structure:` plus `clean_structure`'s `isinstance` guard).
    pub fn build_from_value<S: BookSource>(
        doc: Option<&S>,
        source_path: Option<&Path>,
        structure: Option<&Value>,
        page_number: Option<i64>,
    ) -> Self {
        let shape = structure.map(structure_shape);
        Self::build(doc, source_path, shape.as_ref(), page_number)
    }
}

/// Python's `str(item)` for a structure entry: a string stays as it is,
/// `None` becomes `""` (so the 3-char length filter drops it), and any other
/// JSON value renders in its JSON form (`1` becomes `"1"`).
fn display_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Read the six fields `build_book_context` needs out of a structure `Value`.
///
/// Public because the app's AI structure pass needs it too: the job stores the
/// structure as a `Value`, while [`ai_structure_pass`] takes the typed
/// [`StructureShape`] as the structure to merge *into*. Unknown keys are not
/// modelled — `ai_summary` and the four lists are all that survive a round
/// trip, which is the same set the app writes back.
pub fn structure_shape(value: &Value) -> StructureShape {
    let str_list = |key: &str| -> Vec<String> {
        value
            .get(key)
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(display_string).collect())
            .unwrap_or_default()
    };
    StructureShape {
        toc: str_list("toc"),
        headings: str_list("headings"),
        labels: str_list("labels"),
        ai_summary: value
            .get("ai_summary")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        glossary: value
            .get("glossary")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        names: str_list("names"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stub book: metadata + a TOC, nothing else.
    struct StubDoc {
        title: &'static str,
        author: &'static str,
        toc: Vec<TocEntry>,
    }

    impl StubDoc {
        fn new(toc: Vec<TocEntry>) -> Self {
            StubDoc {
                title: "The Freud Papers",
                author: "  J. Freud  ",
                toc,
            }
        }
    }

    impl BookSource for StubDoc {
        fn meta_title(&self) -> Option<&str> {
            Some(self.title)
        }
        fn meta_author(&self) -> Option<&str> {
            Some(self.author)
        }
        fn toc(&self) -> Option<Vec<TocEntry>> {
            Some(self.toc.clone())
        }
    }

    fn freud_toc() -> Vec<TocEntry> {
        vec![
            TocEntry::new(1, "Preface", 1),
            TocEntry::new(1, "Leonardo da Vinci", 9),
            TocEntry::new(1, "Further Notes", 40),
        ]
    }

    #[test]
    fn metadata_is_trimmed_and_toc_titles_collected() {
        let doc = StubDoc::new(freud_toc());
        let ctx = BookContext::build(Some(&doc), None, None, None);
        assert_eq!(ctx.title, "The Freud Papers");
        // Python: `(meta.get("author") or "").strip()`.
        assert_eq!(ctx.author, "J. Freud");
        assert_eq!(
            ctx.toc,
            vec!["Preface", "Leonardo da Vinci", "Further Notes"]
        );
        assert!(ctx.chapter.is_empty(), "no page number was given");
        assert!(!ctx.is_empty());
    }

    #[test]
    fn chapter_is_the_latest_toc_entry_up_to_the_page() {
        let doc = StubDoc::new(freud_toc());
        // Page 8 (0-based) -> `8 + 1 = 9`, so "Leonardo da Vinci" (page 9)
        // is the current chapter and "Further Notes" (40) is not.
        let ctx = BookContext::build(Some(&doc), None, None, Some(8));
        assert_eq!(ctx.chapter, "Leonardo da Vinci");

        // Page 3 -> only "Preface" qualifies.
        let ctx = BookContext::build(Some(&doc), None, None, Some(3));
        assert_eq!(ctx.chapter, "Preface");

        // Page 0 with a TOC starting at page 1 still picks it up, because
        // Python compares `page <= page_number + 1`.
        let ctx = BookContext::build(Some(&doc), None, None, Some(0));
        assert_eq!(ctx.chapter, "Preface");

        // A page before the whole TOC yields no chapter.
        let toc = vec![TocEntry::new(1, "Late", 50)];
        let doc = StubDoc {
            toc,
            ..StubDoc::new(vec![])
        };
        let ctx = BookContext::build(Some(&doc), None, None, Some(1));
        assert!(ctx.chapter.is_empty());
    }

    #[test]
    fn structure_headings_are_cleaned_and_labels_filtered() {
        let shape = StructureShape {
            toc: vec!["Leonardo da Vinci".to_string()],
            headings: vec![
                "Introduction".to_string(),
                "26 S. Freud, Leonardo da Vinci".to_string(), // endnote fragment
                "Back to text".to_string(),                   // nav link
                "ab".to_string(),                             // too short
                "Introduction".to_string(),                   // duplicate
                "A Real Heading".to_string(),
            ],
            labels: vec!["Publisher".to_string(), "ibid.".to_string()],
            ai_summary: "A book about psychoanalysis.".to_string(),
            glossary: vec![serde_json::json!({"source": "Ich", "target": "آن"})],
            names: vec!["Freud".to_string(), "  ".to_string()],
            ..Default::default()
        };
        let ctx = BookContext::build::<NoSource>(None, None, Some(&shape), None);
        assert_eq!(ctx.headings, vec!["Introduction", "A Real Heading"]);
        assert_eq!(ctx.labels, vec!["Publisher"]);
        assert_eq!(ctx.summary, "A book about psychoanalysis.");
        assert_eq!(ctx.glossary.len(), 1);
        assert_eq!(ctx.names, vec!["Freud", "  "]);
    }

    #[test]
    fn first_source_wins_for_metadata_and_headings() {
        // A document title beats the structure, and structure headings do not
        // overwrite headings that already came from the EPUB.
        let doc = StubDoc::new(vec![]);
        let shape = StructureShape {
            headings: vec!["From Structure".to_string()],
            ..Default::default()
        };
        let ctx = BookContext::build(Some(&doc), None, Some(&shape), None);
        assert_eq!(ctx.title, "The Freud Papers");
        assert_eq!(ctx.headings, vec!["From Structure"]);

        // With no document title, the structure headings are used.
        let ctx = BookContext::build::<NoSource>(None, None, Some(&shape), None);
        assert_eq!(ctx.headings, vec!["From Structure"]);
    }

    #[test]
    fn structure_labels_and_names_always_win() {
        // Unlike headings, `labels` are overwritten by the structure even
        // when a document is present.
        let doc = StubDoc::new(vec![]);
        let shape = StructureShape {
            labels: vec!["Publisher".to_string()],
            names: vec!["Leonardo".to_string()],
            ..Default::default()
        };
        let ctx = BookContext::build(Some(&doc), None, Some(&shape), None);
        assert_eq!(ctx.labels, vec!["Publisher"]);
        assert_eq!(ctx.names, vec!["Leonardo"]);
    }

    #[test]
    fn near_duplicate_of_a_known_title_is_dropped() {
        // "Faith of the Frontless"-style corruption: high word overlap with a
        // TOC entry but not equal to it.
        let known = vec!["Faith of the Frontal Lobe".to_string()];
        let items = vec!["Faith of the Frontal Lobe".to_string()]; // exact -> kept
        assert_eq!(clean_structure_items(&items, 20, &known), items);

        let corrupted = vec!["Faith of the Front".to_string()];
        assert!(clean_structure_items(&corrupted, 20, &known).is_empty());

        // With no `known` list the similarity rule cannot fire.
        assert_eq!(
            clean_structure_items(&corrupted, 20, &[]),
            vec!["Faith of the Front".to_string()]
        );
    }

    #[test]
    fn cleaning_drops_nav_links_endnotes_and_punctuation() {
        let items = vec![
            "Introduction".to_string(),
            "Back to text".to_string(),
            "Return to text.".to_string(),
            "pp. 45".to_string(),
            "The University Press".to_string(),
            "a, b, c, d, e".to_string(), // >= 3 commas
            "Ends with a period.".to_string(),
            "Ends with a comma,".to_string(),
            "   Spaced   Out   ".to_string(),
        ];
        // Two of these survive on purpose:
        //  - "Introduction" matches no rule (`_ENDNOTE_FRAGMENT_RE` wants a
        //    leading number, `pp.`, a bracketed year, or press/university);
        //  - "Ends with a comma," loses its trailing comma in
        //    `normalise_item`'s `.strip(" ;,")`, so the later `endswith(".",
        //    ",")` test never sees it.
        assert_eq!(
            clean_structure_items(&items, 20, &[]),
            vec!["Introduction", "Ends with a comma", "Spaced Out"]
        );
    }

    #[test]
    fn limits_are_respected() {
        let many: Vec<String> = (0..30).map(|i| format!("Heading {i}")).collect();
        assert_eq!(clean_structure_items(&many, 20, &[]).len(), 20);
        assert_eq!(clean_structure_items(&many, 12, &[]).len(), 12);
        assert_eq!(clean_structure_items(&many, 5, &[]).len(), 5);
    }

    #[test]
    fn length_limits_count_characters_not_bytes() {
        // 91 Persian characters = 182 UTF-8 bytes: a byte count would reject
        // it, Python's does not.
        let long: String = "ک".repeat(91);
        assert_eq!(long.len(), 182);
        assert!(clean_structure_items(&[long.clone()], 20, &[]).is_empty());
        let ok: String = "ک".repeat(90);
        assert_eq!(clean_structure_items(&[ok], 20, &[]).len(), 1);
    }

    #[test]
    fn clean_structure_value_tolerates_a_non_object() {
        // Python: `if not isinstance(structure, dict): return structure`.
        let not_dict = serde_json::json!(["headings"]);
        assert_eq!(clean_structure_value(&not_dict), not_dict);
        assert_eq!(
            clean_structure_value(&serde_json::json!(null)),
            serde_json::json!(null)
        );

        let structure = serde_json::json!({
            "toc": ["Real Title"],
            "headings": ["Real Title", "Back to text", "Fine Heading"],
            "labels": ["Publisher"],
        });
        let cleaned = clean_structure_value(&structure);
        assert_eq!(
            cleaned["headings"],
            serde_json::json!(["Real Title", "Fine Heading"])
        );
        // `toc` is untouched by cleaning.
        assert_eq!(cleaned["toc"], serde_json::json!(["Real Title"]));
    }

    #[test]
    fn build_from_value_reads_the_stored_structure() {
        let structure = serde_json::json!({
            "toc": ["Chapter One"],
            "headings": ["Chapter One", "Nav Link"],
            "labels": ["Author(s)"],
            "ai_summary": "Summary here",
            "glossary": [{"source": "a", "target": "b"}],
            "names": ["Zed"],
        });
        let ctx = BookContext::build_from_value::<NoSource>(None, None, Some(&structure), None);
        // "Nav Link" is a *heading named* Nav Link, not one of the EPUB
        // navigation phrases `_NAV_LINK_RE` knows, and it shares no word with
        // "Chapter One", so the 0.6 similarity rule keeps it.
        assert_eq!(ctx.headings, vec!["Chapter One", "Nav Link"]);
        assert_eq!(ctx.summary, "Summary here");
        assert_eq!(ctx.names, vec!["Zed"]);

        // Absent structure -> an empty context, not a panic.
        let empty = BookContext::build_from_value::<NoSource>(None, None, None, None);
        assert!(empty.is_empty());
        assert!(BookContext::build_from_value::<NoSource>(
            None,
            None,
            Some(&serde_json::json!(null)),
            None
        )
        .is_empty());
    }

    #[test]
    fn epub_native_fills_gaps_only() {
        struct EpubDoc {
            native: EpubNative,
        }
        impl BookSource for EpubDoc {
            fn meta_title(&self) -> Option<&str> {
                Some("OPF Title")
            }
            fn meta_author(&self) -> Option<&str> {
                None
            }
            fn epub_native(&self) -> Option<EpubNative> {
                Some(self.native.clone())
            }
        }
        let doc = EpubDoc {
            native: EpubNative {
                title: "Native Title".to_string(),
                author: "Native Author".to_string(),
                toc: vec!["Native TOC".to_string()],
                headings: vec!["Native Heading".to_string()],
                notes: HashMap::new(),
            },
        };

        // A `.epub` path triggers the native reader; its title loses to the
        // document's, its author/toc/headings fill the gaps.
        let ctx = BookContext::build(
            Some(&doc),
            Some(Path::new("/books/book.EPUB")), // case-insensitive, as Python's `.lower()`
            None,
            None,
        );
        assert_eq!(ctx.title, "OPF Title", "document metadata wins");
        assert_eq!(ctx.author, "Native Author");
        assert_eq!(ctx.toc, vec!["Native TOC"]);
        assert_eq!(ctx.headings, vec!["Native Heading"]);

        // A non-EPUB path skips it entirely, even for the same document.
        let ctx = BookContext::build(Some(&doc), Some(Path::new("/books/book.pdf")), None, None);
        assert!(ctx.author.is_empty());
        assert!(ctx.toc.is_empty());
        assert!(ctx.headings.is_empty());
    }

    #[test]
    fn prompt_block_matches_glossary_prompt_block() {
        use crate::glossary::{glossary_prompt_block, GlossaryItem};

        let ctx = BookContext {
            chapter: "Leonardo".to_string(),
            summary: "A study".to_string(),
            glossary: vec![
                serde_json::json!({"source": "Ich", "target": "آن"}),
                serde_json::json!(Vec::<&str>::from(["Uber-Ich", "فرابن"])),
                serde_json::json!({"source": "half", "target": ""}), // incomplete
            ],
            names: vec!["Freud".to_string(), "Leonardo".to_string()],
            ..Default::default()
        };
        let block = ctx.prompt_block();
        assert!(block.starts_with("- Current chapter/section: Leonardo\n"));
        assert!(block.contains("- Book summary: A study\n"));
        assert!(block
            .contains("- Glossary (use EXACTLY these equivalents): Ich = آن; Uber-Ich = فرابن\n"));
        // The names line is *last*, so Python's `"\n".join(parts)` puts no
        // trailing newline on it.
        assert!(block.contains("- Proper names (one transliteration, every time): Freud; Leonardo"));

        // The point of the test: a bare `BookContext` must not drift from the
        // canonical builder in `glossary.rs`.
        let items: Vec<GlossaryItem> = ctx
            .glossary
            .iter()
            .filter_map(GlossaryItem::from_value)
            .collect();
        assert_eq!(
            block,
            glossary_prompt_block(&items, &[], &ctx.names, &ctx.chapter, &ctx.summary)
        );

        // An empty context produces no block at all.
        assert_eq!(BookContext::new().prompt_block(), "");
    }

    #[test]
    fn glossary_pairs_accept_both_shapes() {
        let items = vec![
            serde_json::json!({"source": "a", "target": "b"}),
            serde_json::json!(Vec::<&str>::from(["c", "d"])),
            serde_json::json!(["only-one"]),
            serde_json::json!({"target": "no source"}),
            serde_json::json!("scalar"),
        ];
        assert_eq!(glossary_pairs(&items), vec!["a = b", "c = d"]);
    }

    #[test]
    fn no_source_yields_an_empty_context() {
        let ctx = BookContext::build(Some(&NoSource), None, None, None);
        assert!(ctx.is_empty());
        assert!(ctx.chapter.is_empty());
    }

    /// `structure_shape` is the six-field read the AI structure pass merges
    /// into, so it must take the stored `Value` exactly as `build_book_context`
    /// does — including Python's `str(item)` for a non-string entry.
    #[test]
    fn structure_shape_reads_the_six_fields_and_tolerates_junk() {
        let value = serde_json::json!({
            "toc": ["Preface", 7, null],
            "headings": ["Chapter 1"],
            "labels": ["Activities"],
            "ai_summary": "a Freud collection",
            "glossary": [{"source": "Ich", "target": "فرابن"}],
            "names": ["Freud"],
            "glossary_candidates": ["ignored"],
            "ai": true,
        });
        let shape = structure_shape(&value);
        // `str(item)` on a number and on `None`: "7" and "".
        assert_eq!(shape.toc, vec!["Preface", "7", ""]);
        assert_eq!(shape.headings, vec!["Chapter 1"]);
        assert_eq!(shape.labels, vec!["Activities"]);
        assert_eq!(shape.ai_summary, "a Freud collection");
        assert_eq!(shape.names, vec!["Freud"]);
        assert_eq!(shape.glossary.len(), 1);

        // A non-object is Python's `isinstance(structure, dict)` guard: the
        // empty shape, not a panic.
        let empty = structure_shape(&serde_json::json!("not a structure"));
        assert!(empty.toc.is_empty() && empty.headings.is_empty());
        assert!(empty.ai_summary.is_empty() && empty.glossary.is_empty());
    }
}
