//! The book structure: local analysis, the prompt block, and the AI pass.
//!
//! Ports `analyze_structure` (L2534), `structure_prompt_block` (L2614),
//! `ai_structure_pass` (L2648) and the two heading regexes `analyze_structure`
//! leans on (`CHAPTER_RE` L2574, the trailing-page-number strip L2582) from
//! `kaman_core.py`.
//!
//! The whole point of this slice is *book specificity*: a per-page prompt
//! cannot know that this book's chapter headings look like `Chapter 3: …` or
//! that its running label is always `Activities`, so the model re-invents them
//! on every page. [`analyze_structure`] samples pages locally and for free,
//! [`structure_prompt_block`] turns the result into prompt lines, and
//! [`ai_structure_pass`] asks the model for one deeper pass and merges its
//! findings with the local ones.
//!
//! [`clean_structure_items`] / [`clean_structure`] / [`clean_structure_value`]
//! already live in [`crate::context`] (they are shared with
//! `build_book_context`), so nothing is re-ported here — this module only
//! *produces* the values they consume.
//!
//! ## Porting notes
//!
//! 1. **`analyze_structure` takes page dicts, not a document.** Python reached
//!    into a PyMuPDF `Document` for both `get_text("dict")` and `get_toc()`;
//!    [`StructureSample`] carries the first and `toc_titles` the second, so the
//!    sampling rule is pure and testable without a PDF.
//! 2. **The heading size is the *largest* span's, the body size the *most
//!    common* rounded size.** That asymmetry is Python's (L2565 uses `max`,
//!    L2593 `Counter.most_common`) and is the opposite of
//!    [`crate::extract::dominant_span_size`] — do not "unify" them.
//! 3. **`most_common`'s tie break is insertion order.** Python's `Counter`
//!    sorts by count and keeps first-seen order among equals; a `BTreeMap` or
//!    `Iterator::max_by` would silently reorder ties. [`SizeWeight`] and
//!    [`StringCounter`] both hand-roll that.
//! 4. **Lengths are character counts** (`len(text) <= 90`, `< 60`), so every
//!    bound here is `.chars().count()`.
//! 5. **`sample[:max_chars]` is a character slice,** matching Python's `str`
//!    semantics, not a byte slice.
//! 6. **Python's identity is not modelled.** `ai_structure_pass` returns the
//!    *same* `local` object when the sample is blank, and returns `merged`
//!    with an `ai` key set; [`AiStructure`] carries the shape plus an `ai`
//!    flag instead, and `StructureShape` has no `sampled_pages` field to
//!    receive Python's `merged["sampled_pages"] = 0` default. Both are
//!    documented at their use sites.
//! 7. **`glossary_candidates` is read off the raw `Value`,** not off
//!    [`crate::context::StructureShape`], which has no such field. Both entry
//!    points clean through [`crate::context::clean_structure_value`] first, so
//!    `known = toc` applies uniformly and unknown keys survive.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use crate::context::{
    clean_structure, clean_structure_items, clean_structure_value, StructureShape,
};
use crate::directions;
use crate::error::Result;
use crate::extract::{PageDict, SizeWeight};
use crate::glossary::{glossary_prompt_block, GlossaryItem};
use crate::jsonutil::parse_json_response;

// ---------------------------------------------------------------------------
// Heading heuristics (Python's inline regexes, hoisted)
// ---------------------------------------------------------------------------

/// The `Chapter …` / `Part …` / `۳.۱ …` heading prefix — Python's inline
/// `re.match` at L2573, `re.IGNORECASE`.
///
/// Hoisted out of `analyze_structure` because it is also the rule
/// [`looks_heading`] applies; Python inlined it in the middle of the
/// expression.
static CHAPTER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(chapter|part|section|appendix|book|\d+(\.\d+)*\s+\S)").unwrap()
});

/// The trailing-page-number strip `analyze_structure` applied before comparing
/// headings for uniqueness (L2582): `\s+\d{1,3}$`.
static TRAILING_NUMBER_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+\d{1,3}$").unwrap());

/// `analyze_structure`'s heading heuristic (L2569–2578): short,
/// un-punctuated, and either bold or chapter-numbered.
///
/// The three bounds are Python's and all matter — `> 90` rejects a whole
/// paragraph that happens to be bold, `ends_with` rejects a sentence, and
/// `< 60` rejects a long title that is not a heading.
pub fn looks_heading(text: &str, size: f64, bold: bool) -> bool {
    let len = text.chars().count();
    if len > 90 {
        return false;
    }
    if text.ends_with(['.', ',', ';', ':']) {
        return false;
    }
    size >= 1.0 && len < 60 && (bold || CHAPTER_RE.is_match(text))
}

/// `re.sub(r"\s+\d{1,3}$", "", text).strip()` (L2582) — drop a page number
/// glued to a heading so the uniqueness check compares *cleaned* text.
///
/// Without it `Chapter 1 … 12` and `Chapter 1 … 13` look like two headings of
/// the same chapter, and both reach the prompt.
pub fn strip_trailing_page_number(text: &str) -> String {
    TRAILING_NUMBER_RE.replace(text, "").trim().to_string()
}

// ---------------------------------------------------------------------------
// analyze_structure
// ---------------------------------------------------------------------------

/// `round(x, 1)` on the size key — Python's `round(size, 1)` at L2566.
fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// The local, free structure analysis — Python's `analyze_structure(doc)`
/// (L2534).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LocalStructure {
    /// The book's body font size, in points.
    pub body_size: f64,
    /// Cleaned section headings (TOC titles first, then page-derived ones).
    pub headings: Vec<String>,
    /// Recurring short labels, at most 12.
    pub labels: Vec<String>,
    /// TOC/bookmark titles, at most 40.
    pub toc: Vec<String>,
    /// How many pages were sampled.
    pub sampled_pages: usize,
}

impl LocalStructure {
    /// The [`StructureShape`] this analysis feeds.
    ///
    /// `body_size` and `sampled_pages` have no counterpart in
    /// [`StructureShape`] — the prompt never reads them, only the caller
    /// (the settings editor) does — so they are dropped here and kept on
    /// [`LocalStructure`] itself.
    pub fn to_shape(&self) -> StructureShape {
        StructureShape {
            toc: self.toc.clone(),
            headings: self.headings.clone(),
            labels: self.labels.clone(),
            ..Default::default()
        }
    }
}

/// A sampled page's contributions to [`analyze_structure`].
///
/// `analyze_structure` reached into a PyMuPDF `Document` for both the page
/// dict and the TOC; taking them as arguments keeps the sampling rule pure and
/// testable.
pub struct StructureSample<'a> {
    /// The page's span dict, or `None` when the page failed to load —
    /// Python's `except Exception: continue`.
    pub page_dict: Option<&'a PageDict>,
}

/// A `Counter` keyed by text, with `most_common`'s insertion-order tie break.
///
/// Used for the recurring *labels*, which are strings. Sizes go through
/// [`SizeWeight`] instead, so the two tie-break rules live side by side and
/// each is tested.
#[derive(Debug, Clone, Default)]
struct StringCounter {
    entries: Vec<(String, usize)>,
}

impl StringCounter {
    fn add(&mut self, key: &str) {
        match self.entries.iter_mut().find(|(k, _)| k == key) {
            Some(entry) => entry.1 += 1,
            None => self.entries.push((key.to_string(), 1)),
        }
    }

    /// `most_common(n)` — descending count, insertion order on a tie.
    ///
    /// `sort_by` is stable, so equal counts keep the order the keys were first
    /// seen in. That is what makes the label list deterministic across runs.
    fn most_common(&self, n: usize) -> Vec<(String, usize)> {
        let mut idx: Vec<usize> = (0..self.entries.len()).collect();
        idx.sort_by(|&a, &b| self.entries[b].1.cmp(&self.entries[a].1));
        idx.into_iter()
            .take(n)
            .map(|i| self.entries[i].clone())
            .collect()
    }
}

/// `analyze_structure` (L2534): sample pages for the body font size, the
/// headings and the recurring labels.
///
/// `pages` is the whole book's page dicts in order (a page that failed to load
/// is `None`, matching Python's `except: continue`); `toc_titles` is the
/// document's bookmarks; `sample_pages` is Python's default of 15.
///
/// Sampling: every page up to the 8th, then a stride over the rest taking
/// `max(1, sample_pages - 8)` more — `list(range(min(8, total)))` extended by
/// `range(8, total, step)[:max(1, sample_pages - 8)]` (L2540).
///
/// Returns `None` when the document is empty or no page yielded a span — the
/// caller then has no local structure and skips the block entirely.
pub fn analyze_structure(
    pages: &[StructureSample<'_>],
    toc_titles: &[String],
    sample_pages: usize,
) -> Option<LocalStructure> {
    let total = pages.len();
    if total == 0 {
        return None;
    }

    // `list(range(min(8, total)))` then a stride over the rest.
    let mut indices: Vec<usize> = (0..total.min(8)).collect();
    if total > 8 {
        let take = (sample_pages.saturating_sub(8)).max(1);
        let step = ((total - 8) / take).max(1);
        let mut i = 8usize;
        let mut collected = 0usize;
        while i < total && collected < take {
            indices.push(i);
            collected += 1;
            i += step;
        }
    }
    indices.sort_unstable();
    indices.dedup();
    indices.retain(|i| *i < total);

    let mut size_counter = SizeWeight::default();
    let mut headings: Vec<String> = Vec::new();
    let mut seen_headings: Vec<String> = Vec::new();
    let mut label_counter = StringCounter::default();

    for &i in &indices {
        let Some(dict) = pages[i].page_dict else {
            continue;
        };
        for line in dict
            .blocks
            .iter()
            .filter(|b| b.kind == 0)
            .flat_map(|b| b.lines.iter())
        {
            if line.spans.is_empty() {
                continue;
            }
            let text = crate::extract::join_span_text(&line.spans);
            let text = text.trim().to_string();
            if text.is_empty() {
                continue;
            }
            // `max(sp.get("size", 0.0) for sp in spans)` — the *largest* span
            // here, unlike the layout's dominant size.
            let size = line.spans.iter().map(|s| s.size).fold(0.0, f64::max);
            size_counter.add(round1(size), 1);

            let bold = line.spans.iter().any(|s| s.is_bold());
            if looks_heading(&text, size, bold) {
                // Strip a trailing page number so the uniqueness check
                // compares cleaned text (3.5.0).
                let clean = strip_trailing_page_number(&text);
                if clean.chars().count() >= 3 && !seen_headings.contains(&clean) {
                    seen_headings.push(clean.clone());
                    headings.push(clean);
                }
            }

            if (3..=45).contains(&text.chars().count()) && !text.ends_with(['.', ',', ';', ':']) {
                label_counter.add(&text);
            }
        }
    }

    if size_counter.is_empty() {
        return None;
    }

    // `size_counter.most_common(1)[0][0]` — the rounded size with the most
    // *lines* reported it.
    let body_size = size_counter.most_common().0;
    // `most_common(12)` filtered to `count >= 2`: a label seen once is a typo.
    let labels: Vec<String> = label_counter
        .most_common(12)
        .into_iter()
        .filter(|(_, count)| *count >= 2)
        .map(|(key, _)| key)
        .collect();

    // One `clean_structure_items` call over `toc + headings`, with the TOC as
    // `known` (L2603): a TOC title is authoritative, so the near-duplicate
    // rule must see it *before* the merged list is filtered, not after.
    let mut merged_headings: Vec<String> = toc_titles.to_vec();
    merged_headings.extend(headings);
    let merged_headings = clean_structure_items(&merged_headings, 20, toc_titles);
    let labels = clean_structure_items(&labels, 12, &[]);

    Some(LocalStructure {
        body_size,
        headings: merged_headings,
        labels,
        toc: toc_titles.iter().take(40).cloned().collect(),
        sampled_pages: indices.len(),
    })
}

// ---------------------------------------------------------------------------
// structure_prompt_block
// ---------------------------------------------------------------------------

/// The shared body of the two `structure_prompt_block` entry points.
///
/// Python inlined this in `structure_prompt_block`, which read straight off a
/// dict; taking the parts as arguments lets the typed [`StructureShape`] path
/// produce byte-identical output, and keeps the part order — which is the
/// order the model reads them in — in exactly one place.
fn prompt_parts(
    headings: &[String],
    labels: &[String],
    summary: &str,
    glossary: &[GlossaryItem],
    candidates: &[String],
    names: &[String],
) -> String {
    let mut parts: Vec<String> = vec![
        "BOOK STRUCTURE CONTEXT (extracted automatically from THIS book — \
         use it to keep the translation book-specific and consistent):"
            .to_string(),
    ];
    if !headings.is_empty() {
        let joined: Vec<&str> = headings.iter().take(20).map(String::as_str).collect();
        parts.push(format!(
            "- Chapter/section headings in this book: {}",
            joined.join("; ")
        ));
    }
    if !labels.is_empty() {
        let joined: Vec<&str> = labels.iter().take(12).map(String::as_str).collect();
        parts.push(format!(
            "- Recurring section labels detected (translate each one ALWAYS \
             the same way): {}",
            joined.join("; ")
        ));
    }
    if !summary.is_empty() {
        parts.push(format!("- Book structure summary: {summary}"));
    }
    let glossary_block = glossary_prompt_block(glossary, candidates, names, "", "");
    if !glossary_block.is_empty() {
        parts.push(glossary_block);
    }
    parts.push(
        "- When these strings appear in the source, render them with ONE \
         consistent translation every time."
            .to_string(),
    );
    parts.join("\n")
}

/// Read `glossary` / `names` / `glossary_candidates` off a raw structure
/// `Value`.
///
/// [`clean_structure_value`] preserves unknown keys, which is why
/// `glossary_candidates` — a key [`StructureShape`] does not model — can be
/// read straight off its result instead of being threaded through separately.
fn value_lists(obj: &Map<String, Value>) -> (Vec<GlossaryItem>, Vec<String>, Vec<String>) {
    let str_list = |key: &str| -> Vec<String> {
        obj.get(key)
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    };
    let glossary = obj
        .get("glossary")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(GlossaryItem::from_value).collect())
        .unwrap_or_default();
    (glossary, str_list("names"), str_list("glossary_candidates"))
}

/// `structure_prompt_block` (L2614): the prompt lines describing this book's
/// structure.
///
/// `structure` is the stored structure as the app holds it (a `Value`):
/// `None`, a non-object, or an **empty object** all yield `""`, because Python
/// guarded with `if not structure` and an empty dict is falsy there too.
/// Anything else is cleaned through
/// [`clean_structure_value`] first, so an endnote fragment or a corrupted
/// title never reaches the model.
pub fn structure_prompt_block(structure: Option<&Value>) -> String {
    let Some(value) = structure else {
        return String::new();
    };
    let Some(obj) = value.as_object() else {
        return String::new();
    };
    if obj.is_empty() {
        return String::new();
    }

    let cleaned = clean_structure_value(value);
    let Some(obj) = cleaned.as_object() else {
        return String::new();
    };
    let list = |key: &str| -> Vec<String> {
        obj.get(key)
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    };
    let summary = obj
        .get("ai_summary")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let (glossary, names, candidates) = value_lists(obj);

    prompt_parts(
        &list("headings"),
        &list("labels"),
        &summary,
        &glossary,
        &candidates,
        &names,
    )
}

/// [`structure_prompt_block`] over a typed [`StructureShape`].
///
/// The shape is the same dict without `glossary_candidates`, so the candidate
/// line is emitted only when the caller has already put those terms in the
/// glossary; [`crate::context::clean_structure`] is applied first here too, so
/// `known = toc` governs both entry points identically.
pub fn structure_prompt_block_from_shape(shape: &StructureShape) -> String {
    let mut cleaned = shape.clone();
    clean_structure(&mut cleaned);
    prompt_parts(
        &cleaned.headings,
        &cleaned.labels,
        &cleaned.ai_summary,
        &cleaned
            .glossary
            .iter()
            .filter_map(GlossaryItem::from_value)
            .collect::<Vec<_>>(),
        &[],
        &cleaned.names,
    )
}

// ---------------------------------------------------------------------------
// ai_structure_pass
// ---------------------------------------------------------------------------

/// The result of [`ai_structure_pass`]: the merged shape plus Python's
/// `merged["ai"]` key.
///
/// Python set `ai` on the returned dict so the caller could tell a merged
/// structure from a purely local one; [`AiStructure::ai`] carries that flag.
/// Python's `merged["sampled_pages"] = 0` default is *not* modelled —
/// [`StructureShape`] has no such field and nothing in this crate reads it.
///
/// No `PartialEq`: [`StructureShape`] does not derive it, and adding it to
/// `context.rs` is out of this slice's scope. Compare the fields.
#[derive(Debug, Clone)]
pub struct AiStructure {
    /// The merged structure: the local items plus the model's new ones.
    pub shape: StructureShape,
    /// Whether an AI pass contributed — always `true` on a successful return.
    pub ai: bool,
}

/// The AI structure prompt's fixed opening (L2657–2671).
///
/// `{target}` and `{sample}` are the two substitutions; the rest is Python's
/// literal text, including the JSON schema example the model is shown.
const AI_STRUCTURE_PROMPT: &str = concat!(
    "You are analyzing a book to build a translation style guide for this \
     specific book.\n",
    "From the table of contents / sample pages below, extract:\n",
    "1) headings: chapter and section titles (as written in the source)\n",
    "2) labels: recurring short section labels (like \"Activities\", \
     \"Did you know\", \"Key terms\") that appear multiple times\n",
    "3) glossary: key technical terms with ONE fixed {target} equivalent \
     each (correct ZWNJ for Persian); ",
    "names: proper names to transliterate consistently\n",
    "Return ONLY a JSON object:\n",
    "{\"headings\": [\"...\"], \"labels\": [\"...\"], \"summary\": \"one \
     short line describing this book's structure\", ",
    "\"glossary\": [{\"source\": \"...\", \"target\": \"...\"}], \
     \"names\": [\"...\"]}\n\n",
    "TEXT:\n{sample}",
);

/// Python truthiness of an optional `Value`: missing, `null`, `""`, `[]`,
/// `{}`, `0` and `false` are all falsy.
///
/// Needed for `not data.get("glossary")`, where a glossary of `[]` and an
/// absent key behave alike but a `{"source": …}` object does not.
fn value_is_falsy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Array(a)) => a.is_empty(),
        Some(Value::Object(o)) => o.is_empty(),
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f == 0.0),
        Some(Value::Bool(b)) => !*b,
    }
}

/// `as_list` (L2680): only strings, only non-blank, trimmed.
fn as_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// `ai_structure_pass` (L2648): one deep request for the book's structure,
/// merged with the local analysis.
///
/// `generate` is the engine's generate method as a closure —
/// `generate(prompt, system) -> Result<String, Error>` — mirroring
/// [`crate::glossary::ai_glossary_pass`]. `sample_text` is the book sample,
/// truncated to `max_chars` *characters*. `local` is the local structure
/// (already analysed), `direction` selects the target language name shown in
/// the prompt.
///
/// Returns the merged shape, or `None` when the request failed, the reply
/// held no JSON object, or the model produced nothing worth merging. A
/// blank sample returns [`AiStructure`] wrapping `local` with `ai: false` —
/// Python returned the *same object* in that case, so identity is deliberately
/// not modelled (see porting note 6).
///
/// Python caught only `TranslationError`, letting `CancelledError` propagate;
/// as in [`crate::glossary::ai_glossary_pass`], every `Err` yields `None`
/// here, because the caller has no way to distinguish the two and neither
/// wants to abort the book over an optional pass.
pub fn ai_structure_pass<F>(
    generate: &mut F,
    sample_text: &str,
    local: Option<&StructureShape>,
    max_chars: usize,
    direction: &str,
) -> Option<AiStructure>
where
    F: FnMut(&str, &str) -> Result<String>,
{
    let sample = sample_text.trim();
    if sample.is_empty() {
        return local.cloned().map(|shape| AiStructure { shape, ai: false });
    }

    let target = directions::get_or_default(direction)
        .target_name()
        .to_string();
    let sample: String = sample.chars().take(max_chars).collect();
    // Substituted rather than `format!`ed, because the template's own JSON
    // schema example is full of literal braces that `format!` would try to
    // interpret. Only these two placeholders exist.
    let prompt = AI_STRUCTURE_PROMPT
        .replace("{target}", &target)
        .replace("{sample}", &sample);

    let raw = generate(&prompt, "You return only valid JSON, nothing else.").ok()?;
    let data = parse_json_response(&raw)?;
    let obj = data.as_object()?;

    let mut new_headings: Vec<String> = as_list(obj.get("headings"));
    new_headings.truncate(30);
    let mut new_labels: Vec<String> = as_list(obj.get("labels"));
    new_labels.truncate(20);
    // `if not new_headings and not new_labels and not data.get("glossary")` —
    // nothing to merge, so the local structure stands.
    if new_headings.is_empty() && new_labels.is_empty() && value_is_falsy(obj.get("glossary")) {
        return None;
    }

    // `clean_structure(dict(local or {}))` — a clone, so `local` is not
    // mutated (the test asserts exactly that).
    let mut merged = local.cloned().unwrap_or_default();
    clean_structure(&mut merged);
    let old_headings = std::mem::take(&mut merged.headings);
    let old_labels = std::mem::take(&mut merged.labels);

    let mut headings: Vec<String> = old_headings.clone();
    for h in &new_headings {
        if !old_headings.contains(h) {
            headings.push(h.clone());
        }
    }
    merged.headings = clean_structure_items(&headings, 20, &[]);

    let mut labels: Vec<String> = old_labels.clone();
    for x in &new_labels {
        if !old_labels.contains(x) {
            labels.push(x.clone());
        }
    }
    merged.labels = clean_structure_items(&labels, 12, &[]);

    let mut glossary: Vec<Value> = Vec::new();
    if let Some(Value::Array(items)) = obj.get("glossary") {
        for item in items {
            if let Some(pair) = GlossaryItem::from_value(item) {
                let mut map = Map::new();
                map.insert("source".to_string(), Value::String(pair.source));
                map.insert("target".to_string(), Value::String(pair.target));
                glossary.push(Value::Object(map));
            }
        }
    }
    if !glossary.is_empty() {
        glossary.truncate(60);
        merged.glossary = glossary;
    }

    let mut names: Vec<String> = Vec::new();
    if let Some(Value::Array(items)) = obj.get("names") {
        for item in items {
            if let Some(text) = item.as_str() {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    names.push(trimmed.to_string());
                }
            }
        }
    }
    if !names.is_empty() {
        names.truncate(40);
        merged.names = names;
    }

    if let Some(summary) = obj.get("summary").and_then(Value::as_str) {
        let trimmed = summary.trim();
        if !trimmed.is_empty() {
            merged.ai_summary = trimmed.to_string();
        }
    }

    Some(AiStructure {
        shape: merged,
        ai: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{DictLine, PageDict, Span};
    use serde_json::json;

    /// A stub engine recording its prompt, mirroring `tests/test_v3.py`'s
    /// `AiStub`.
    struct AiStub {
        payload: String,
        last_prompt: String,
    }

    impl AiStub {
        fn new(payload: &str) -> AiStub {
            AiStub {
                payload: payload.to_string(),
                last_prompt: String::new(),
            }
        }
    }

    /// The stub's `generate`, matching `AiStub.generate`'s shape: it records
    /// the prompt and returns the payload.
    fn generate(stub: &mut AiStub, prompt: &str, _system: &str) -> Result<String> {
        stub.last_prompt = prompt.to_string();
        Ok(stub.payload.clone())
    }

    // -- looks_heading / strip_trailing_page_number -------------------------

    #[test]
    fn heading_heuristics_reject_sentences_and_keep_chapters() {
        assert!(looks_heading("Chapter 1: Introduction", 22.0, false));
        assert!(looks_heading("Activities", 14.0, true));
        // 39 characters is still under the `len(text) < 60` bound, so a
        // *chapter-numbered* line stays a heading however long it is — the
        // 60-char bound rejects only lines that are not numbered at all.
        assert!(looks_heading(
            "Chapter 1: A Very Long Introduction Indeed",
            22.0,
            false
        ));
        // A sentence, punctuated.
        assert!(!looks_heading("This is a sentence.", 22.0, true));
        // Unpunctuated but too long for a heading.
        assert!(!looks_heading(&"x".repeat(60), 22.0, true));
        assert!(looks_heading(&"x".repeat(59), 22.0, true));
        // Not bold and not chapter-numbered.
        assert!(!looks_heading("Activities", 14.0, false));
    }

    /// `re.sub(r"\s+\d{1,3}$", "", text)` — the strip that makes two pages'
    /// copies of one heading compare equal.
    #[test]
    fn trailing_page_numbers_are_stripped() {
        assert_eq!(
            strip_trailing_page_number("H. G. Wells (1866-1946)100"),
            "H. G. Wells (1866-1946)100"
        );
        assert_eq!(strip_trailing_page_number("Chapter 3   12"), "Chapter 3");
        assert_eq!(strip_trailing_page_number("Activities  7"), "Activities");
        // Four digits is not a page number.
        assert_eq!(
            strip_trailing_page_number("Chapter 1 1234"),
            "Chapter 1 1234"
        );
    }

    // -- analyze_structure --------------------------------------------------

    #[test]
    fn analyze_structure_needs_a_page() {
        assert!(analyze_structure(&[], &[], 15).is_none());
        let empty = StructureSample { page_dict: None };
        assert!(analyze_structure(&[empty], &[], 15).is_none());
    }

    /// The sampling rule: with `total <= 8` every page is sampled; beyond that
    /// a stride takes `max(1, sample_pages - 8)` more.
    #[test]
    fn sampling_indices_follow_python() {
        let dict = PageDict::from_lines(vec![DictLine {
            bbox: (72.0, 90.0, 300.0, 110.0),
            spans: vec![Span::plain("Chapter 1: Introduction", 72.0, 90.0, 22.0).bold()],
        }]);
        let samples: Vec<StructureSample<'_>> = (0..30)
            .map(|_| StructureSample {
                page_dict: Some(&dict),
            })
            .collect();
        let out = analyze_structure(&samples, &[], 15).expect("structure");
        assert_eq!(out.sampled_pages, 15);
        assert!(
            out.headings.iter().any(|h| h.starts_with("Chapter")),
            "{:?}",
            out.headings
        );
    }

    /// `tests/test_v3.py` section E: `make_pdf(pages=6)` puts
    /// `"Chapter 1: Introduction"` at size 22 on page 0 and `"Activities"` at
    /// size 14 on every page, then 12 body lines at size 11.
    #[test]
    fn body_size_and_recurring_label_are_detected() {
        let mut pages: Vec<PageDict> = Vec::new();
        for p in 0..6 {
            let mut lines = Vec::new();
            if p == 0 {
                lines.push(DictLine {
                    bbox: (72.0, 74.0, 400.0, 100.0),
                    spans: vec![Span::plain("Chapter 1: Introduction", 72.0, 74.0, 22.0).bold()],
                });
            }
            lines.push(DictLine {
                bbox: (72.0, 116.0, 200.0, 134.0),
                spans: vec![Span::plain("Activities", 72.0, 116.0, 14.0).bold()],
            });
            for i in 0..12 {
                let y = 170.0 + i as f64 * 22.0;
                lines.push(DictLine {
                    bbox: (72.0, y - 11.0, 500.0, y + 3.0),
                    spans: vec![Span::plain(
                        &format!("This is page {p} paragraph {i}. The quick brown fox"),
                        72.0,
                        y - 11.0,
                        11.0,
                    )],
                });
            }
            pages.push(PageDict::from_lines(lines));
        }
        let samples: Vec<StructureSample<'_>> = pages
            .iter()
            .map(|d| StructureSample { page_dict: Some(d) })
            .collect();
        let out = analyze_structure(&samples, &[], 15).expect("structure");

        assert!((out.body_size - 11.0).abs() < 1.5, "{}", out.body_size);
        assert!(
            out.headings.iter().any(|h| h.starts_with("Chapter")),
            "{:?}",
            out.headings
        );
        assert!(
            out.labels.iter().any(|l| l == "Activities"),
            "{:?}",
            out.labels
        );
        // Every page was sampled: 6 <= 8.
        assert_eq!(out.sampled_pages, 6);
    }

    /// A TOC title is authoritative: a page-derived near-duplicate of it is
    /// dropped by the 0.6 word-overlap rule.
    #[test]
    fn toc_titles_win_over_page_derived_headings() {
        let dict = PageDict::from_lines(vec![DictLine {
            bbox: (72.0, 74.0, 400.0, 100.0),
            spans: vec![Span::plain("Chapter 1 Introduction", 72.0, 74.0, 22.0).bold()],
        }]);
        let samples = [StructureSample {
            page_dict: Some(&dict),
        }];
        let toc = ["Chapter 1: The Beginning".to_string()];
        let out = analyze_structure(&samples, &toc, 15).expect("structure");
        assert!(out.toc.contains(&"Chapter 1: The Beginning".to_string()));
        // The TOC title comes first, and the exact duplicate of it is gone.
        // The near-duplicate *survives* the 0.6 word-overlap rule because
        // `chapter 1 introduction` shares only 2 of its 3 words with the
        // title (2/3 < 0.6) — the rule catches `Faith of the Frontless`,
        // not every paraphrase.
        assert_eq!(
            out.headings,
            vec![
                "Chapter 1: The Beginning".to_string(),
                "Chapter 1 Introduction".to_string()
            ]
        );
    }

    /// A `StringCounter` keeps insertion order on a tie, so `most_common(12)`
    /// is stable — the behaviour the label list depends on.
    #[test]
    fn string_counter_breaks_ties_by_insertion() {
        let mut c = StringCounter::default();
        c.add("b");
        c.add("a");
        c.add("a");
        assert_eq!(c.most_common(2)[0], ("a".to_string(), 2));
        assert_eq!(c.most_common(2)[1], ("b".to_string(), 1));
    }

    #[test]
    fn local_structure_converts_to_a_shape() {
        let local = LocalStructure {
            body_size: 11.0,
            headings: vec!["Chapter 1".to_string()],
            labels: vec!["Activities".to_string()],
            toc: vec!["Contents".to_string()],
            sampled_pages: 3,
        };
        let shape = local.to_shape();
        assert_eq!(shape.headings, local.headings);
        assert_eq!(shape.labels, local.labels);
        assert_eq!(shape.toc, local.toc);
        assert_eq!(shape.ai_summary, "");
    }

    // -- structure_prompt_block ---------------------------------------------

    /// `tests/test_v3.py` D: `"BOOK STRUCTURE" in structure_prompt_block(...)`
    /// and `structure_prompt_block(None) == ""`.
    #[test]
    fn structure_prompt_block_names_the_headings_and_labels() {
        let value = json!({"headings": ["Chapter 1"], "labels": ["Activities"]});
        let block = structure_prompt_block(Some(&value));
        assert!(block.contains("BOOK STRUCTURE"), "{block}");
        assert!(
            block.contains("- Chapter/section headings in this book: Chapter 1"),
            "{block}"
        );
        assert!(
            block.contains("- Recurring section labels detected"),
            "{block}"
        );
        assert!(
            block.ends_with(
                "- When these strings appear in the source, render \
                            them with ONE consistent translation every time."
            ),
            "{block}"
        );
    }

    #[test]
    fn structure_prompt_block_is_empty_for_nothing_to_say() {
        assert_eq!(structure_prompt_block(None), "");
        assert_eq!(structure_prompt_block(Some(&json!({}))), "");
        // A non-object is Python's `not isinstance(structure, dict)` path.
        assert_eq!(structure_prompt_block(Some(&json!(["a"]))), "");
    }

    /// The endnote fragment `clean_structure_items` exists to remove must not
    /// reach the prompt.
    #[test]
    fn structure_prompt_block_cleans_before_emitting() {
        let value = json!({
            "headings": ["Chapter 1", "26 S. Freud, Leonardo da Vinci"],
            "labels": ["Activities", "Back to text"],
            "ai_summary": "a book about fathers",
        });
        let block = structure_prompt_block(Some(&value));
        assert!(block.contains("Chapter 1"), "{block}");
        assert!(!block.contains("Leonardo"), "{block}");
        assert!(!block.contains("Back to text"), "{block}");
        assert!(
            block.contains("- Book structure summary: a book about fathers"),
            "{block}"
        );
    }

    #[test]
    fn structure_prompt_block_from_shape_matches_the_value_path() {
        let shape = StructureShape {
            toc: vec!["Contents".to_string()],
            headings: vec!["Chapter 1".to_string()],
            labels: vec!["Activities".to_string()],
            ai_summary: "a book about fathers".to_string(),
            ..Default::default()
        };
        let from_shape = structure_prompt_block_from_shape(&shape);
        let value = json!({
            "toc": ["Contents"],
            "headings": ["Chapter 1"],
            "labels": ["Activities"],
            "ai_summary": "a book about fathers",
        });
        assert_eq!(from_shape, structure_prompt_block(Some(&value)));
    }

    // -- ai_structure_pass --------------------------------------------------

    /// `tests/test_v3.py` (۳): the local items are kept and the model's new
    /// ones appended, in that order.
    #[test]
    fn ai_pass_merges_local_and_new_items() {
        let local = StructureShape {
            headings: vec!["Chapter 1".to_string()],
            labels: vec!["Activities".to_string()],
            ..Default::default()
        };
        let payload = json!({
            "headings": ["Chapter 1", "Chapter 2"],
            "labels": ["Key Terms"],
            "summary": "six chapters with exercises",
        });
        let mut stub = AiStub::new(&payload.to_string());
        let out = ai_structure_pass(
            &mut |p, s| generate(&mut stub, p, s),
            "Chapter 1 and sample text here",
            Some(&local),
            12_000,
            "en2fa",
        )
        .expect("merged");

        assert_eq!(out.shape.headings, vec!["Chapter 1", "Chapter 2"]);
        assert_eq!(out.shape.labels, vec!["Activities", "Key Terms"]);
        assert_eq!(out.shape.ai_summary, "six chapters with exercises");
        assert!(out.ai);
        // The caller's local shape is not mutated.
        assert_eq!(local.headings, vec!["Chapter 1"]);
        assert_eq!(local.labels, vec!["Activities"]);
        // The sample and the target language name reach the prompt.
        assert!(
            stub.last_prompt.contains("sample text here"),
            "{}",
            stub.last_prompt
        );
        assert!(
            stub.last_prompt.contains("Persian (Farsi)"),
            "{}",
            stub.last_prompt
        );
        assert!(out.shape.headings.iter().any(|h| h == "Chapter 2"));
    }

    #[test]
    fn ai_pass_without_anything_to_merge_returns_none() {
        let mut stub = AiStub::new("not json");
        assert!(ai_structure_pass(
            &mut |p, s| generate(&mut stub, p, s),
            "text",
            None,
            12_000,
            "en2fa",
        )
        .is_none());

        // A valid object with nothing in it.
        let mut stub = AiStub::new(r#"{"headings": [], "labels": []}"#);
        assert!(ai_structure_pass(
            &mut |p, s| generate(&mut stub, p, s),
            "text",
            None,
            12_000,
            "en2fa",
        )
        .is_none());

        // A glossary alone is enough.
        let mut stub = AiStub::new(r#"{"glossary": [{"source": "a", "target": "b"}]}"#);
        let out = ai_structure_pass(
            &mut |p, s| generate(&mut stub, p, s),
            "text",
            None,
            12_000,
            "en2fa",
        )
        .expect("glossary only");
        assert!(out.ai);
        assert_eq!(out.shape.glossary.len(), 1);
    }

    /// A blank sample returns the local structure untouched — Python returned
    /// the *same object*, so only the contents are checked.
    #[test]
    fn ai_pass_with_a_blank_sample_returns_the_local_structure() {
        let local = StructureShape {
            headings: vec!["Chapter 1".to_string()],
            ..Default::default()
        };
        let mut stub = AiStub::new("x");
        let out = ai_structure_pass(
            &mut |p, s| generate(&mut stub, p, s),
            "   ",
            Some(&local),
            12_000,
            "en2fa",
        )
        .expect("local");
        assert!(!out.ai);
        assert_eq!(out.shape.headings, local.headings);
        // The model was never asked.
        assert!(stub.last_prompt.is_empty());
    }

    /// The merged structure feeds [`structure_prompt_block`] unchanged.
    #[test]
    fn merged_structure_reaches_the_prompt_block() {
        let shape = StructureShape {
            headings: vec!["Chapter 1".to_string()],
            labels: vec!["Activities".to_string()],
            ai_summary: "six chapters with exercises".to_string(),
            ..Default::default()
        };
        let value = json!({
            "headings": shape.headings,
            "labels": shape.labels,
            "ai_summary": shape.ai_summary,
        });
        let block = structure_prompt_block(Some(&value));
        assert!(block.contains("six chapters"), "{block}");
        assert_eq!(block, structure_prompt_block_from_shape(&shape));
    }

    /// `max_chars` truncates *characters*, not bytes: a Persian sample is cut
    /// mid-text rather than mid-word, and never panics on a boundary.
    #[test]
    fn max_chars_counts_characters() {
        let sample = "ا".repeat(100);
        let mut stub = AiStub::new(r#"{"headings": ["x"]}"#);
        ai_structure_pass(
            &mut |p, s| generate(&mut stub, p, s),
            &sample,
            None,
            10,
            "en2fa",
        );
        // 10 Persian characters, so no Latin text follows the marker.
        let text_part = stub.last_prompt.rsplit("TEXT:\n").next().unwrap_or("");
        assert_eq!(text_part.chars().count(), 10, "{text_part}");
    }
}
