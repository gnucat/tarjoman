//! Book glossary: deterministic candidate extraction, the prompt block, and
//! the one-shot AI glossary pass.
//!
//! Ports `extract_glossary_candidates`, `glossary_prompt_block` and
//! `ai_glossary_pass` (L5693–5775) from `kaman_core.py`.
//!
//! The point of the whole slice is *consistency*: a book must render one proper
//! name one way and one technical term one equivalent, on every page. The
//! candidates are found locally and for free (repetition counts over the
//! sample), the AI is asked only to pick the equivalents, and the resulting
//! table is replayed into every page prompt through
//! [`glossary_prompt_block`].
//!
//! Porting notes:
//!
//! 1. **[`extract_glossary_candidates`] ranks by insertion order, not
//!    alphabetically.** Python's `Counter.most_common` is a stable sort on the
//!    count, so equal counts keep the order the terms were first *seen* in.
//!    A `BTreeMap` would silently reorder ties; this uses a `Vec` plus
//!    `sort_by(|a, b| b.1.cmp(&a.1))`, which is stable, and only reads the
//!    top `limit * 2` entries — the same window Python's
//!    `most_common(limit * 2)` takes.
//! 2. **Length bounds are character counts**, never bytes: `len(term) >= 3`
//!    and `[^*\n]{3,60}` both count characters in Python, so a Persian or
//!    Arabic candidate is judged on `.chars().count()`.
//! 3. **The AI pass takes a `generate` closure, not an engine.** Python passed
//!    `engine`; [`ai_glossary_pass`] takes the closure the engine's method
//!    resolves to, so it stays testable without a network — the same shape
//!    [`crate::qc`] uses.
//! 4. **A failed request is `None`, never an error.** Python caught
//!    `TranslationError` and returned `None`: the glossary is an optimisation,
//!    so a quota or transient failure must not stop the book. Rust's closure
//!    returns `Result`, and both `Err` variants (including `Cancelled`, which
//!    Python did *not* catch) yield `None` — see the deviation note on
//!    [`ai_glossary_pass`].
//! 5. **Overlap with [`crate::context::BookContext::prompt_block`].** That
//!    method emits the chapter, summary, glossary and names lines for a
//!    context it already holds; [`glossary_prompt_block`] is the free function
//!    Python exposed, taking its inputs as arguments and additionally able to
//!    emit the *candidate* line when no glossary pairs exist yet. The
//!    caller picks; `context.rs` was left alone on purpose.

use std::cmp::Reverse;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::directions;
use crate::error::Result;
use crate::jsonutil::parse_json_response;

// ---------------------------------------------------------------------------
// Candidate extraction
// ---------------------------------------------------------------------------

/// Two adjacent capitalised words — a person's name or a school of thought.
///
/// `of|the|de|van|von` may sit between them, so `University of Toronto`
/// matches as one candidate.
static CAPITALISED_PAIR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:[A-Z][a-z]{2,})(?:\s+(?:of|the|de|van|von)\s+|\s+)(?:[A-Z][a-z]{2,})")
        .unwrap()
});

/// `*emphasised text*` — an italic term, worth double weight.
static ITALIC_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\*([^*\n]{3,60})\*").unwrap());

/// `"quoted text"` or `“quoted text”`.
static QUOTED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[“"]([^”"\n]{3,60})[”"]"#).unwrap());

/// A capitalised word of four or more letters inside a heading.
static HEADING_WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Z][a-z]{3,}\b").unwrap());

/// Words too common to be worth a glossary entry — the chapter numbering
/// vocabulary of the source books.
const STOP_TERMS: [&str; 6] = ["The", "This", "That", "Chapter", "Part", "Evidence"];

/// A candidate term and how many times it was seen (with its weight).
type Scored = (String, usize);

/// Repeatable proper names and technical terms in a sample of the book.
///
/// `texts` are the sample passages (blank ones ignored), `headings` the
/// section titles, `limit` the maximum number returned — Python's
/// `extract_glossary_candidates(texts, headings=None, limit=60)`.
///
/// Weights: a capitalised pair scores 1, an italic term 2, a quoted phrase 1,
/// and each qualifying word in a heading 1. A term survives only with weight
/// 2 or more, length 3 characters or more, and not in [`STOP_TERMS`]; ties are
/// broken by first appearance.
pub fn extract_glossary_candidates(
    texts: &[&str],
    headings: &[String],
    limit: usize,
) -> Vec<String> {
    let joined = texts
        .iter()
        .copied()
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n");

    // Insertion-ordered counts, so `most_common`'s tie order is preserved.
    let mut keys: Vec<String> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut add = |key: String, weight: usize| match keys.iter().position(|k| *k == key) {
        Some(pos) => counts[pos] += weight,
        None => {
            keys.push(key);
            counts.push(weight);
        }
    };

    for m in CAPITALISED_PAIR_RE.find_iter(&joined) {
        add(m.as_str().trim().to_string(), 1);
    }
    for caps in ITALIC_RE.captures_iter(&joined) {
        if let Some(inner) = caps.get(1) {
            add(inner.as_str().trim().to_string(), 2);
        }
    }
    for caps in QUOTED_RE.captures_iter(&joined) {
        if let Some(inner) = caps.get(1) {
            add(inner.as_str().trim().to_string(), 1);
        }
    }
    for heading in headings {
        for m in HEADING_WORD_RE.find_iter(heading) {
            add(m.as_str().to_string(), 1);
        }
    }

    // `counts.most_common(limit * 2)` — a stable sort on the count, keeping
    // only enough of the ranking to filter afterwards.
    let mut scored: Vec<Scored> = keys.iter().cloned().zip(counts.iter().copied()).collect();
    scored.sort_by_key(|scored| Reverse(scored.1));
    scored.truncate(limit.saturating_mul(2));

    scored
        .into_iter()
        .filter(|(term, n)| {
            *n >= 2 && !STOP_TERMS.contains(&term.as_str()) && term.chars().count() >= 3
        })
        .take(limit)
        .map(|(term, _)| term)
        .collect()
}

// ---------------------------------------------------------------------------
// Glossary items
// ---------------------------------------------------------------------------

/// One translation pair: a source term and the equivalent it must always take.
///
/// Python stored these as plain dicts (`{"source": ..., "target": ...}`) or as
/// 2-element lists; [`GlossaryItem::from_value`] accepts both shapes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GlossaryItem {
    /// The term as it appears in the source language.
    pub source: String,
    /// The equivalent to use, every time.
    pub target: String,
}

impl GlossaryItem {
    /// Read a pair out of a JSON value, accepting both shapes Python accepted:
    /// `{"source": "x", "target": "y"}` and `["x", "y"]`.
    ///
    /// Returns `None` when either side is missing or blank, which is how the
    /// Python `item.get("source") and item.get("target")` test behaved.
    pub fn from_value(value: &Value) -> Option<GlossaryItem> {
        match value {
            Value::Object(map) => {
                let source = map.get("source").and_then(Value::as_str)?;
                let target = map.get("target").and_then(Value::as_str)?;
                let item = GlossaryItem {
                    source: source.trim().to_string(),
                    target: target.trim().to_string(),
                };
                (!item.source.is_empty() && !item.target.is_empty()).then_some(item)
            }
            Value::Array(pair) if pair.len() == 2 => {
                let source = pair[0].as_str()?.trim();
                let target = pair[1].as_str()?.trim();
                if source.is_empty() || target.is_empty() {
                    return None;
                }
                Some(GlossaryItem {
                    source: source.to_string(),
                    target: target.to_string(),
                })
            }
            _ => None,
        }
    }

    /// The `source = target` line the prompts use.
    pub fn pair(&self) -> String {
        format!("{} = {}", self.source, self.target)
    }
}

/// What the AI glossary pass returned — Python's
/// `{"glossary": [...], "names": [...], "summary": "..."}` dict.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AiGlossary {
    /// Chosen equivalents, capped at 60.
    pub glossary: Vec<GlossaryItem>,
    /// Proper names with one agreed transliteration, capped at 40.
    pub names: Vec<String>,
    /// One short line about the book; empty when the model gave none.
    pub summary: String,
}

impl AiGlossary {
    /// True when there is nothing to put in a prompt.
    pub fn is_empty(&self) -> bool {
        self.glossary.is_empty() && self.names.is_empty() && self.summary.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Prompt block
// ---------------------------------------------------------------------------

/// The glossary/names/chapter lines prepended to every page prompt.
///
/// Python's `glossary_prompt_block(glossary, candidates, names, chapter,
/// summary)`. Parts are emitted in this order — chapter, summary, glossary,
/// names, candidates — and joined with `"\n"`:
///
/// - the glossary line wins over the candidate line: when pairs exist,
///   [`extract_glossary_candidates`] output is dropped, because the model has
///   already been asked to choose equivalents and a second list would invite
///   it to vary them;
/// - at most 60 pairs and 40 names/candidates are emitted, matching Python's
///   `pairs[:60]` / `name_list[:40]` / `cand[:40]` slices.
pub fn glossary_prompt_block(
    glossary: &[GlossaryItem],
    candidates: &[String],
    names: &[String],
    chapter: &str,
    summary: &str,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !chapter.is_empty() {
        parts.push(format!("- Current chapter/section: {chapter}"));
    }
    if !summary.is_empty() {
        parts.push(format!("- Book summary: {summary}"));
    }

    let pairs: Vec<String> = glossary
        .iter()
        .take(60)
        .filter(|item| !item.source.is_empty() && !item.target.is_empty())
        .map(GlossaryItem::pair)
        .collect();
    if !pairs.is_empty() {
        parts.push(format!(
            "- Glossary (use EXACTLY these equivalents): {}",
            pairs.join("; ")
        ));
    }

    let name_list: Vec<&str> = names
        .iter()
        .map(|n| n.trim())
        .filter(|n| !n.is_empty())
        .take(40)
        .collect();
    if !name_list.is_empty() {
        parts.push(format!(
            "- Proper names (one transliteration, every time): {}",
            name_list.join("; ")
        ));
    }

    if pairs.is_empty() {
        let cand: Vec<&str> = candidates
            .iter()
            .map(|c| c.trim())
            .filter(|c| !c.is_empty())
            .take(40)
            .collect();
        if !cand.is_empty() {
            parts.push(format!(
                "- Key terms/names in this book (choose ONE equivalent for each and never vary it): {}",
                cand.join("; ")
            ));
        }
    }

    parts.join("\n")
}

// ---------------------------------------------------------------------------
// The AI pass
// ---------------------------------------------------------------------------

/// Build a translation glossary for the book in one request.
///
/// `generate` is the engine's generate method as a closure —
/// `generate(prompt, system) -> Result<String, Error>` — and `system` is
/// Python's `"You return only valid JSON."`. `sample_text` is truncated to
/// 10 000 characters, exactly as Python sliced `sample_text[:10000]`
/// (characters, not bytes).
///
/// Returns `None` when the request failed, when the reply holds no JSON
/// object, or when the model produced neither pairs nor names. A failed
/// request is deliberately *not* an error: the book translates without a
/// glossary rather than stopping. Python caught only `TranslationError`, so a
/// `CancelledError` propagated; here every `Err` yields `None`, because the
/// caller has no way to distinguish the two and neither wants to abort the
/// book over an optional pass.
pub fn ai_glossary_pass<F>(
    generate: &mut F,
    sample_text: &str,
    direction: &str,
    candidates: &[String],
) -> Option<AiGlossary>
where
    F: FnMut(&str, &str) -> Result<String>,
{
    let d = directions::get_or_default(direction);
    let cand: Vec<&str> = candidates.iter().take(60).map(String::as_str).collect();
    let sample: String = sample_text.chars().take(10_000).collect();
    let prompt = format!(
        "Build a translation glossary for this book ({src} -> {tgt}). From the \
         sample and candidate terms, pick the key technical terms and proper \
         names that must be translated/transliterated the same way on every \
         page. For Persian target use established academic equivalents with \
         correct ZWNJ (e.g. خدا\u{200C}ناباور). Return ONLY JSON: \
         '{{\"glossary\": [{{\"source\": \"...\", \"target\": \"...\"}}], \
         \"names\": [\"...\"], \"summary\": \"one short line about the book\"}}\n\
         CANDIDATES: {candidates}\nSAMPLE:\n{sample}",
        src = d.source_name(),
        tgt = d.target_name(),
        candidates = cand.join("; "),
        sample = sample,
    );

    let raw = generate(&prompt, "You return only valid JSON.").ok()?;
    let data = parse_json_response(&raw)?;
    let obj = data.as_object()?;

    let mut glossary: Vec<GlossaryItem> = Vec::new();
    if let Some(Value::Array(items)) = obj.get("glossary") {
        for item in items {
            if let Some(pair) = GlossaryItem::from_value(item) {
                glossary.push(pair);
            }
        }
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
    if glossary.is_empty() && names.is_empty() {
        return None;
    }

    glossary.truncate(60);
    names.truncate(40);
    let summary = obj
        .get("summary")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    Some(AiGlossary {
        glossary,
        names,
        summary,
    })
}

/// The system prompt the AI glossary pass uses — Python's literal string.
pub const GLOSSARY_SYSTEM: &str = "You return only valid JSON.";

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const Z: char = '\u{200C}';

    /// Ports `test_glossary_candidates_and_block`
    /// (`tests/test_quality_350.py`).
    #[test]
    fn candidates_and_prompt_block() {
        let texts = [
            "Sigmund Freud wrote about atheism. Freud and the defective \
             father hypothesis. Sigmund Freud again on *atheism* and \
             *defective father* patterns in history.",
        ];
        let headings = vec!["Freud and Fathers".to_string()];
        let candidates = extract_glossary_candidates(&texts, &headings, 60);
        assert!(
            candidates.iter().any(|c| c.contains("Freud")),
            "{candidates:?}"
        );

        let glossary = vec![GlossaryItem {
            source: "atheist".to_string(),
            target: format!("خدا{Z}ناباور"),
        }];
        let block = glossary_prompt_block(
            &glossary,
            &candidates,
            &["Sigmund Freud".to_string()],
            "2. Evidence",
            "",
        );
        assert!(block.contains("atheist = "), "{block}");
        assert!(block.contains("Current chapter"), "{block}");
        assert!(block.contains("Sigmund Freud"), "{block}");
    }

    /// The candidate line is replaced, not appended to, once the glossary
    /// holds real pairs.
    #[test]
    fn pairs_win_over_candidates() {
        let glossary = vec![GlossaryItem {
            source: "atheism".to_string(),
            target: "خدانابوری".to_string(),
        }];
        let block = glossary_prompt_block(&glossary, &["Sigmund Freud".to_string()], &[], "", "");
        assert!(block.contains("atheism = خدانابوری"), "{block}");
        assert!(!block.contains("Key terms/names"), "{block}");

        // Without pairs the candidates are the only list.
        let block = glossary_prompt_block(&[], &["Sigmund Freud".to_string()], &[], "", "");
        assert!(block.contains("Key terms/names in this book"), "{block}");
        assert!(block.contains("Sigmund Freud"), "{block}");
    }

    /// Every part is optional, and an empty input yields an empty block.
    #[test]
    fn block_parts_are_optional() {
        assert_eq!(glossary_prompt_block(&[], &[], &[], "", ""), "");
        let block = glossary_prompt_block(&[], &[], &["A".to_string()], "ch", "sum");
        assert_eq!(
            block,
            "- Current chapter/section: ch\n- Book summary: sum\n\
             - Proper names (one transliteration, every time): A"
        );
    }

    /// `Counter.most_common` tie order is *first appearance*, not alphabetical.
    #[test]
    fn ties_keep_first_appearance_order() {
        // "Beta Gamma" and "Alpha Beta" both score 2, so only the order they
        // were first *seen* in separates them.
        let texts = ["Beta Gamma one. Alpha Beta two. Beta Gamma three. Alpha Beta four."];
        let candidates = extract_glossary_candidates(&texts, &[], 60);
        let pos = |t: &str| candidates.iter().position(|c| c == t);
        let a = pos("Beta Gamma");
        let b = pos("Alpha Beta");
        assert!(a.is_some() && b.is_some(), "{candidates:?}");
        assert!(
            a < b,
            "Beta Gamma should precede Alpha Beta: {candidates:?}"
        );
    }

    /// The stop list, the length floor and the `limit` cap all bite.
    #[test]
    fn stop_terms_short_terms_and_limit() {
        // A term seen twice in two *separate* runs reaches n >= 2. Inside one
        // run the non-overlapping pair regex only matches the first, so the
        // repetition has to come from distinct occurrences.
        let texts = ["Real Terms here.", "Real Terms there."];
        let candidates = extract_glossary_candidates(&texts, &[], 60);
        assert!(
            candidates.contains(&"Real Terms".to_string()),
            "{candidates:?}"
        );

        // "The" is on the stop list, so a heading full of it yields nothing.
        let headings = vec!["The The The".to_string()];
        let candidates = extract_glossary_candidates(&["x"], &headings, 60);
        assert!(!candidates.contains(&"The".to_string()), "{candidates:?}");

        // A term under three characters never survives, however often it is
        // repeated: the Python filter is `len(term) >= 3`.
        let candidates = extract_glossary_candidates(&["ab ab ab"], &[], 60);
        assert!(!candidates.contains(&"ab".to_string()), "{candidates:?}");

        // `limit` caps the result.
        let texts: Vec<&str> = vec![
            "Alpha Beta one. Gamma Delta two. Echo Foxtrot three.",
            "Alpha Beta one. Gamma Delta two. Echo Foxtrot three.",
        ];
        assert_eq!(extract_glossary_candidates(&texts, &[], 1).len(), 1);
        assert_eq!(extract_glossary_candidates(&texts, &[], 60).len(), 3);
    }

    /// Weights are per Python: italics count double, headings count once.
    #[test]
    fn italic_terms_are_weighted_double() {
        let texts = ["Solo italic mention. And *emphasis* alone."];
        // A single italic term scores 2 and survives; a capitalised pair seen
        // once scores 1 and is dropped.
        let candidates = extract_glossary_candidates(&texts, &[], 60);
        assert!(
            candidates.contains(&"emphasis".to_string()),
            "{candidates:?}"
        );
        assert!(
            !candidates.contains(&"Solo italic".to_string()),
            "{candidates:?}"
        );
    }

    /// Character counts, not bytes: a Persian candidate is judged on chars.
    #[test]
    fn counts_are_characters_not_bytes() {
        // Six Persian characters inside an italic run: 3+ chars, so it counts.
        let texts = ["متن با *واژهٔ* فارسی"];
        let candidates = extract_glossary_candidates(&texts, &[], 60);
        assert!(candidates.contains(&"واژهٔ".to_string()), "{candidates:?}");
    }

    /// `GlossaryItem::from_value` accepts both shapes and rejects blanks.
    #[test]
    fn glossary_items_accept_both_shapes() {
        let from_obj = GlossaryItem::from_value(&json!({"source": "a", "target": "b"}));
        assert_eq!(
            from_obj,
            Some(GlossaryItem {
                source: "a".to_string(),
                target: "b".to_string()
            })
        );
        let from_array = GlossaryItem::from_value(&json!(["c", "d"]));
        assert_eq!(
            from_array,
            Some(GlossaryItem {
                source: "c".to_string(),
                target: "d".to_string()
            })
        );
        assert_eq!(GlossaryItem::from_value(&json!({"source": "a"})), None);
        assert_eq!(
            GlossaryItem::from_value(&json!({"source": "", "target": "b"})),
            None
        );
        assert_eq!(GlossaryItem::from_value(&json!(42)), None);
        assert_eq!(from_obj.unwrap().pair(), "a = b");
    }

    /// The AI pass reads the model's pairs and names, and truncates.
    #[test]
    fn ai_pass_parses_pairs_and_names() {
        let mut calls: Vec<String> = Vec::new();
        let payload = json!({
            "glossary": [{"source": "atheism", "target": "خداناباور"}, {"source": "x"}],
            "names": ["Sigmund Freud", "  ", "Ida Straus"],
            "summary": "  A book about atheism.  ",
        });
        let mut gen = |prompt: &str, system: &str| {
            calls.push(prompt.to_string());
            assert_eq!(system, GLOSSARY_SYSTEM);
            Ok(payload.to_string())
        };
        let out = ai_glossary_pass(&mut gen, "sample", "en2fa", &["atheism".to_string()])
            .expect("glossary");
        assert_eq!(out.glossary.len(), 1);
        assert_eq!(out.glossary[0].target, "خداناباور");
        assert_eq!(
            out.names,
            vec!["Sigmund Freud".to_string(), "Ida Straus".to_string()]
        );
        assert_eq!(out.summary, "A book about atheism.");
        assert_eq!(calls.len(), 1);
        assert!(calls[0].contains("CANDIDATES: atheism"), "{}", calls[0]);
        assert!(
            calls[0].contains("English -> Persian (Farsi)"),
            "{}",
            calls[0]
        );
    }

    /// A failed request, a non-object reply and an empty result are all `None`.
    #[test]
    fn ai_pass_degrades_to_none() {
        let mut boom =
            |_prompt: &str, _system: &str| -> Result<String> { Err(crate::Error::quota("429")) };
        assert_eq!(ai_glossary_pass(&mut boom, "s", "en2fa", &[]), None);

        let mut not_json = |_p: &str, _s: &str| Ok("no braces here".to_string());
        assert_eq!(ai_glossary_pass(&mut not_json, "s", "en2fa", &[]), None);

        let mut empty = |_p: &str, _s: &str| {
            Ok(json!({"glossary": [], "names": [], "summary": "x"}).to_string())
        };
        assert_eq!(ai_glossary_pass(&mut empty, "s", "en2fa", &[]), None);

        // A summary alone is *not* enough: Python returned `None` when both
        // the glossary and the names came back empty, summary included.
        let mut summary_only = |_p: &str, _s: &str| {
            Ok(json!({"glossary": [], "names": [], "summary": "one line"}).to_string())
        };
        assert_eq!(ai_glossary_pass(&mut summary_only, "s", "en2fa", &[]), None);

        // One name is enough to keep the result.
        let mut name_only = |_p: &str, _s: &str| {
            Ok(
                json!({"glossary": [], "names": ["Sigmund Freud"], "summary": "one line"})
                    .to_string(),
            )
        };
        let out = ai_glossary_pass(&mut name_only, "s", "en2fa", &[]).unwrap();
        assert_eq!(out.summary, "one line");
        assert!(!out.is_empty());
    }

    /// `sample_text` is capped at 10 000 *characters*.
    #[test]
    fn sample_text_is_capped_in_characters() {
        let sample = "ا".repeat(20_000);
        let mut seen = String::new();
        let mut gen = |prompt: &str, _system: &str| {
            seen = prompt.to_string();
            Ok(json!({"names": ["A"]}).to_string())
        };
        let _ = ai_glossary_pass(&mut gen, &sample, "en2fa", &[]);
        let after = seen.split("SAMPLE:\n").nth(1).unwrap_or("");
        assert_eq!(after.chars().count(), 10_000, "{}", after.chars().count());
    }
}
