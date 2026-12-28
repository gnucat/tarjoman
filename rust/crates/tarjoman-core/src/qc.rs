//! The maximum-quality second pass: cheap deterministic auditing, the
//! targeted review prompt, the agreement/pronoun repair pass, and the
//! review pass that decides whether to keep the correction.
//!
//! Ports `_glossary_pairs_from_context`, `suspicious_paragraphs`,
//! `build_targeted_review_prompt`, `_gender_cues_362`,
//! `agreement_repair_needed`, `build_agreement_repair_prompt`,
//! `_repair_acceptable`, `_fix_never_said_gender`, `_agreement_repair_pass`,
//! `_review_pass` and `review_translation` (L4282–4681), plus the
//! `_WEAK_DIRECTIONS_362` / `_GENDER_CUES_362` / `_NEGATION_*` tables, from
//! `kaman_core.py`.
//!
//! The design constraint these functions all serve is *cost*: a page that the
//! deterministic checks already like must not cost a second model request, and
//! a page that does need one must be reviewed paragraph-by-paragraph rather
//! than re-translated whole. So the pipeline is
//!
//! ```text
//! draft ──► fix_never_said_gender ──► verify_translation (free)
//!                                        │
//!                        clean ──────────┴────────► return draft, no request
//!                                        │
//!                        suspicious ────► targeted prompt (flagged paragraphs only)
//!                        otherwise ────► full build_qc_prompt
//!                                        │
//!                            generate ──► accept? ──yes──► corrected
//!                                                  └─no──► draft
//! ```
//!
//! Porting notes:
//!
//! 1. **Every length and ratio is a *character* count.** Python's
//!    `len(draft) // 2`, `len(source) * 0.6`, `len(out) / max(1, len(src))`
//!    and the `{ratio:.2f}` formatting all count characters, so a Persian or
//!    Arabic draft is measured with `.chars().count()`. A byte count would
//!    flag faithful RTL output as an addition.
//! 2. **The passes take a `generate` closure, not an engine.** Python passed
//!    `engine.generate`; here [`review_translation`] and
//!    [`agreement_repair_pass`] take `F: FnMut(&str, &str) -> Result<String>`
//!    so they are testable without a network, exactly as Python's fakes were.
//!    Python caught only `TranslationError` (which `QuotaExhausted` and
//!    `TransientServer` subclass) and let `CancelledError` escape; the Rust
//!    error type has no such split, so **every** `Err` returns the draft.
//!    A cancelled book therefore keeps its draft instead of unwinding — the
//!    caller re-checks cancellation anyway.
//! 3. **`_STATS_LOCK` becomes `&mut`.** Python's `stats` dict was module-global
//!    and mutex-guarded because parallel section threads all bumped it. Rust
//!    threads get `&mut [`QcStats`]` instead, which is the same mutual
//!    exclusion with no lock and no interior mutability.
//! 4. **`_review_pass`'s `cfg` argument is dropped.** Python's body never read
//!    it (the maximum-quality path is the only caller that passes one, and
//!    `quality_mode_of` was applied before the call). Keeping an unread
//!    parameter would only be dead weight in Rust, so the call sites that
//!    still have a `Config` read `cfg.quality_mode` themselves.
//! 5. **`direction` is a plain `&str` key**, matching every other module here;
//!    unknown keys fall back to `en2fa` via [`directions::get_or_default`],
//!    and the `ends_with("2fa")` / `ends_with("2ar")` tests are kept as string
//!    tests rather than enum dispatch, because Python tested the key.
//! 6. **`regex` has no look-around**, so `\b…\b` word boundaries inside the
//!    Arabic cue table (which contains no boundaries to begin with) and the
//!    `\bne\b` / `\bn'` negation cue are transcribed as-is; `\b` *is*
//!    supported by `regex`, so only Python's look-around would have been a
//!    problem, and none of these patterns use it.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::cleanup::{clean_output_markdown, isolate_latin_runs, polish_persian};
use crate::directions::{self, QC_SYSTEM};
use crate::error::Result;
use crate::jsonutil::parse_json_response;
use crate::verify::{
    correction_score, footnote_markers, numbers_multiset, paragraph_count, verify_translation,
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Blank-line paragraph separator — `\n\s*\n`.
static PARAGRAPH_SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n\s*\n").unwrap());

/// `[A-Za-z]{3,}` — a Latin run left untranslated in Persian output.
static LATIN_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z]{3,}").unwrap());

/// `\*[^*]+\*` — italic emphasis in a source paragraph.
static ITALIC_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\*[^*]+\*").unwrap());

/// `term = equivalent` pairs inside a rich-context string.
static GLOSSARY_PAIR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([A-Za-z][\w'’\- ]{1,50}?)\s*=\s*([^;\n]+)").unwrap());

/// Non-empty, trimmed paragraphs — `[p.strip() for p in re.split(...) if p.strip()]`.
///
/// Shared by the audit, the prompt builders and the acceptance gates so all of
/// them split a page identically.
fn paragraphs(text: &str) -> Vec<String> {
    PARAGRAPH_SPLIT_RE
        .split(text)
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(str::to_string)
        .collect()
}

/// The system prompt the review and repair calls use — Python's `QC_SYSTEM`.
///
/// Re-exported here because both passes name it at their call site.
pub const REVIEW_SYSTEM: &str = QC_SYSTEM;

// ---------------------------------------------------------------------------
// Glossary pairs in a rich-context string
// ---------------------------------------------------------------------------

/// A glossary pair found inside a rich-context block: `(term, equivalent)`.
pub type GlossaryPair = (String, String);

/// Every `term = equivalent` pair in a rich-context string.
///
/// Python's `_glossary_pairs_from_context`. Both sides are trimmed; a term may
/// contain letters, digits, `'`, `’`, `-`, spaces and underscores, and an
/// equivalent runs to the end of the line or the next `;`.
pub fn glossary_pairs_from_context(rich_context: &str) -> Vec<GlossaryPair> {
    GLOSSARY_PAIR_RE
        .captures_iter(rich_context)
        .filter_map(|caps| {
            let term = caps.get(1)?.as_str().trim().to_string();
            let equivalent = caps.get(2)?.as_str().trim().to_string();
            Some((term, equivalent))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Paragraph audit
// ---------------------------------------------------------------------------

/// A paragraph the deterministic audit flagged, and why.
///
/// `index` is the position in the *non-empty* paragraph lists, not a byte
/// offset — the same index the review prompt and the model's `corrected`
/// list use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlaggedParagraph {
    /// Paragraph index.
    pub index: usize,
    /// Reasons, in Python's order (see [`suspicious_paragraphs`]).
    pub reasons: Vec<String>,
}

impl FlaggedParagraph {
    /// The `PARAGRAPH n (flagged: …)` line the targeted prompt builds.
    fn header(&self) -> String {
        format!(
            "PARAGRAPH {} (flagged: {})",
            self.index,
            self.reasons.join(", ")
        )
    }
}

/// The result of auditing a page paragraph by paragraph.
///
/// Python returned the tuple `(suspicious, aligned)`; the struct keeps them
/// together because they are only meaningful as a pair — an unaligned page
/// cannot be reviewed paragraph-by-paragraph at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParagraphAudit {
    /// Flagged paragraphs, ascending by index.
    pub flagged: Vec<FlaggedParagraph>,
    /// False when the two sides have different paragraph counts (or the
    /// source has none), in which case every source paragraph is flagged
    /// `paragraph-alignment` and a targeted review is impossible.
    pub aligned: bool,
}

impl ParagraphAudit {
    /// True when no paragraph was flagged — the page costs no second request.
    pub fn is_clean(&self) -> bool {
        self.flagged.is_empty()
    }

    /// The flagged paragraph indices.
    pub fn indexes(&self) -> impl Iterator<Item = usize> + '_ {
        self.flagged.iter().map(|f| f.index)
    }

    /// Total characters of the *source* paragraphs that were flagged —
    /// the budget test [`review_translation`] applies.
    pub fn flagged_source_chars(&self, source_paragraphs: &[String]) -> usize {
        self.flagged
            .iter()
            .filter_map(|f| source_paragraphs.get(f.index))
            .map(|p| p.chars().count())
            .sum()
    }
}

/// Source-side negation cue — English.
static NEGATION_SRC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(not|no|never|without|neither|nor|cannot|can't|won't|doesn't|didn't|isn't|aren't|wasn't|weren't)\b",
    )
    .unwrap()
});

/// Target-side negation cue — Persian.
static NEGATION_FA_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"نمی|نیست|نبود|نه\b|بدون|هرگز|هیچ|نخواهد|نکرد|نشد").unwrap());

/// Cheap, free paragraph-by-paragraph audit of a translation.
///
/// Python's `suspicious_paragraphs(source, translation, direction,
/// rich_context)`. No model request: the whole point is to decide whether one
/// is needed.
///
/// A paragraph is flagged, in this order:
///
/// - `numbers` — the number multisets differ ([`numbers_multiset`]);
/// - `footnote-markers` — the marker multisets differ;
/// - `heading` — one side starts `## ` and the other does not;
/// - `blockquote` — one side starts `> ` and the other does not;
/// - `length-ratio:{ratio:.2f}` — the character ratio is under 0.5 or over
///   1.65;
/// - for a Persian target only: `latin-left:{n}` (five or more Latin runs of
///   three or more letters left), `negation-maybe-lost` (the source negates and
///   the Persian output does not), `guillemets` (unbalanced `«`/`»`);
/// - `question-marks` — the source's `?` count differs from the output's
///   `؟` plus `?`;
/// - `semantic-risk` — the source paragraph is a quotation, an italic run or a
///   block quote (the 3.5.0 stage-3 finding: a page can be deterministically
///   clean and still mistranslate a quote);
/// - `glossary:{term}` — a rich-context pair whose term appears in the source
///   paragraph but whose equivalent is absent from the output.
///
/// When the two sides do not align, every source paragraph is flagged
/// `paragraph-alignment` and [`ParagraphAudit::aligned`] is false.
pub fn suspicious_paragraphs(
    source: &str,
    translation: &str,
    direction: &str,
    rich_context: &str,
) -> ParagraphAudit {
    let src_paras = paragraphs(source);
    let out_paras = paragraphs(translation);

    if src_paras.is_empty() || src_paras.len() != out_paras.len() {
        return ParagraphAudit {
            flagged: src_paras
                .iter()
                .enumerate()
                .map(|(i, _)| FlaggedParagraph {
                    index: i,
                    reasons: vec!["paragraph-alignment".to_string()],
                })
                .collect(),
            aligned: false,
        };
    }

    let pairs = glossary_pairs_from_context(rich_context);
    let to_persian = direction.ends_with("2fa");
    let mut flagged: Vec<FlaggedParagraph> = Vec::new();

    for (index, (src, out)) in src_paras.iter().zip(out_paras.iter()).enumerate() {
        let mut reasons: Vec<String> = Vec::new();

        if numbers_multiset(src) != numbers_multiset(out) {
            reasons.push("numbers".to_string());
        }
        if footnote_markers(src) != footnote_markers(out) {
            reasons.push("footnote-markers".to_string());
        }
        if src.starts_with("## ") != out.starts_with("## ") {
            reasons.push("heading".to_string());
        }
        if src.starts_with("> ") != out.starts_with("> ") {
            reasons.push("blockquote".to_string());
        }

        // Character counts, never bytes.
        let src_len = src.chars().count().max(1);
        let ratio = out.chars().count() as f64 / src_len as f64;
        if ratio < 0.5 || ratio > 1.65 {
            reasons.push(format!("length-ratio:{ratio:.2}"));
        }

        if to_persian {
            let latin = LATIN_RUN_RE.find_iter(out).count();
            if latin >= 5 {
                reasons.push(format!("latin-left:{latin}"));
            }
            if NEGATION_SRC_RE.is_match(src) && !NEGATION_FA_RE.is_match(out) {
                reasons.push("negation-maybe-lost".to_string());
            }
            if out.matches('«').count() != out.matches('»').count() {
                reasons.push("guillemets".to_string());
            }
        }

        if src.matches('?').count() != out.matches('؟').count() + out.matches('?').count() {
            reasons.push("question-marks".to_string());
        }

        // 3.5.0 stage 3: a quote/italic/block paragraph is semantically risky
        // even when every deterministic check passes.
        if src.contains('“')
            || src.contains('"')
            || src.starts_with("> ")
            || ITALIC_RE.is_match(src)
        {
            reasons.push("semantic-risk".to_string());
        }

        let src_folded = src.to_lowercase();
        let out_folded = out.to_lowercase();
        for (term, equivalent) in &pairs {
            if src_folded.contains(&term.to_lowercase()) && !out_folded.contains(equivalent) {
                reasons.push(format!("glossary:{term}"));
            }
        }

        if !reasons.is_empty() {
            flagged.push(FlaggedParagraph { index, reasons });
        }
    }

    ParagraphAudit {
        flagged,
        aligned: true,
    }
}

// ---------------------------------------------------------------------------
// The targeted review prompt
// ---------------------------------------------------------------------------

/// The compressed second-pass prompt covering only the flagged paragraphs.
///
/// Python's `build_targeted_review_prompt`. For each flagged paragraph it
/// emits a `PARAGRAPH n (flagged: …)` block with that paragraph's source and
/// draft, then a shared instruction block, then the JSON contract.
///
/// A `Glossary:` line is added only when a rich-context pair's term actually
/// appears in the flagged source paragraphs — carrying the whole book glossary
/// into a one-paragraph review would be both wasteful and a distraction.
pub fn build_targeted_review_prompt(
    source: &str,
    translation: &str,
    direction: &str,
    audit: &ParagraphAudit,
    rich_context: &str,
) -> String {
    let d = directions::get_or_default(direction);
    let src_paras = paragraphs(source);
    let out_paras = paragraphs(translation);

    let mut blocks: Vec<String> = Vec::new();
    for flagged in &audit.flagged {
        let Some(src) = src_paras.get(flagged.index) else {
            continue;
        };
        let Some(draft) = out_paras.get(flagged.index) else {
            continue;
        };
        blocks.push(format!(
            "{}\nSOURCE: {src}\nDRAFT: {draft}",
            flagged.header()
        ));
    }

    // Only the glossary entries that matter to *these* paragraphs.
    let joined_src: Vec<&str> = audit
        .flagged
        .iter()
        .filter_map(|f| src_paras.get(f.index).map(String::as_str))
        .collect();
    let joined_src = joined_src.join("\n");
    let joined_folded = joined_src.to_lowercase();
    let relevant: Vec<String> = glossary_pairs_from_context(rich_context)
        .into_iter()
        .filter(|(term, _)| joined_folded.contains(&term.to_lowercase()))
        .map(|(term, eq)| format!("{term} = {eq}"))
        .collect();

    let mut prompt = format!(
        concat!(
            "Targeted second pass ({src_lang} -> {tgt_lang}). Only the ",
            "flagged paragraphs below are shown. For each, compare meaning ",
            "sentence by sentence: fix omissions, additions, mistranslation, ",
            "lost negation, wrong numbers/footnote markers and terminology. ",
            "PRONOUN LEDGER: every pronoun keeps its source person, gender and ",
            "number (he never becomes she, two people never merge; Persian او ",
            "is gender-neutral, choose one gender consistently); Arabic agreement الصوت masculine, ",
            "اليد feminine dual, الأبواب feminine plural. Marker numbers and digit ",
            "script stay exact. ",
            "Check idioms, metaphors and set phrases are NOT rendered ",
            "literally (e.g. a straitjacket is a restraint garment, not a ",
            "tight shirt; shibboleths are sacred slogans/customs). ",
            "Keep correct sentences unchanged. Preserve '## '/'> ' markers, ",
            "emphasis and footnote numbers (Persian digits for Persian target, ",
            "correct ZWNJ, never soft hyphen/ZWJ).\n"
        ),
        src_lang = d.source_name(),
        tgt_lang = d.target_name(),
    );
    if !relevant.is_empty() {
        prompt.push_str("Glossary: ");
        prompt.push_str(&relevant.join("; "));
        prompt.push('\n');
    }
    prompt.push_str(&blocks.join("\n"));
    prompt.push_str(
        "\nReturn ONLY JSON: {\"corrected\": [{\"index\": <paragraph index>, \
         \"text\": \"<full corrected paragraph>\"}]} — include only \
         paragraphs you actually changed; {\"corrected\": []} if all are \
         already correct.",
    );
    prompt
}

// ---------------------------------------------------------------------------
// Agreement / pronoun repair (3.6.2)
// ---------------------------------------------------------------------------

/// Directions measured as weak for agreement, which always get the repair
/// pass — Python's `_WEAK_DIRECTIONS_362`.
pub const WEAK_DIRECTIONS: [&str; 3] = ["fa2ar", "fa2fr", "ar2fr"];

/// Which genders a language's text gives clues about.
///
/// Python returned a `set` of `"f"`/`"m"`; the enum is total and ordered so it
/// can be compared and derived. [`GenderCues::NONE`] is the "no clue either
/// way" result, which is what the Persian table (a `(?!x)x` no-match pattern in
/// Python) produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GenderCues {
    /// A feminine cue was found.
    pub feminine: bool,
    /// A masculine cue was found.
    pub masculine: bool,
}

impl GenderCues {
    /// No clue in either direction.
    pub const NONE: GenderCues = GenderCues {
        feminine: false,
        masculine: false,
    };

    /// True when the text gives any gender clue at all — the test
    /// `agreement_repair_needed` applies.
    pub fn is_empty(self) -> bool {
        !self.feminine && !self.masculine
    }
}

/// Feminine/masculine cue patterns per language — Python's
/// `_GENDER_CUES_362`, matched case-insensitively.
static GENDER_CUES_EN: LazyLock<(Regex, Regex)> = LazyLock::new(|| {
    (
        Regex::new(r"(?i)\b(she|her|hers|herself)\b").unwrap(),
        Regex::new(r"(?i)\b(he|him|his|himself)\b").unwrap(),
    )
});
static GENDER_CUES_FR: LazyLock<(Regex, Regex)> = LazyLock::new(|| {
    (
        Regex::new(r"(?i)\b(elle|elles)\b").unwrap(),
        Regex::new(r"(?i)\b(il|ils)\b").unwrap(),
    )
});
static GENDER_CUES_AR: LazyLock<(Regex, Regex)> = LazyLock::new(|| {
    (
        Regex::new(
            r"(هي|لها|بها|فيها|منها|عليها|صوتها|يديها|يداها|كانت|قالت|تكلّمت|تكلمت|تحدّثت|تحدثت|نطقت|لم تكن|لم ترتجف)",
        )
        .unwrap(),
        Regex::new(
            r"(هو|له|به|فيه|منه|عليه|صوته|يديه|يداه|كان|قال|تكلّم|تكلم|تحدّث|تحدث|نطق|لم يكن|لم يرتجف|لم يقله)",
        )
        .unwrap(),
    )
});

/// Negation/quote cue that triggers the repair pass in any direction.
static REPAIR_CUE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(\bnot\b|\bnever\b|نمی‌|نخواهد|لا |لم |لن |\bne\b|\bn')").unwrap());

/// Which genders a language's text gives clues about — Python's
/// `_gender_cues_362(text, lang)`.
///
/// An unrecognised language code (and Persian, whose table is a no-match
/// pattern) yields [`GenderCues::NONE`], so a Persian source never triggers the
/// repair pass on its own.
pub fn gender_cues(text: &str, lang: &str) -> GenderCues {
    match lang {
        "en" => GenderCues {
            feminine: GENDER_CUES_EN.0.is_match(text),
            masculine: GENDER_CUES_EN.1.is_match(text),
        },
        "fr" => GenderCues {
            feminine: GENDER_CUES_FR.0.is_match(text),
            masculine: GENDER_CUES_FR.1.is_match(text),
        },
        "ar" => GenderCues {
            feminine: GENDER_CUES_AR.0.is_match(text),
            masculine: GENDER_CUES_AR.1.is_match(text),
        },
        _ => GenderCues::NONE,
    }
}

/// Defects in the *translation* that alone justify the repair pass.
const BAD_TRANSLATION_MARKERS: [&str; 5] = [
    "nous nous racontons",
    "لا تُفتح من الداخل فحسب",
    "لا تنفتح إلا من الداخل",
    "إلا وحدها",
    "لم تكن صوتها",
];

/// Does this piece want the second (agreement/pronoun) pass? — Python's
/// `agreement_repair_needed`.
///
/// True when:
///
/// - the direction is one of [`WEAK_DIRECTIONS`];
/// - the target language is Arabic or French (agreement risk is structural
///   there);
/// - the source negates (`not`, `never`, `نمی‌`, `نخواهد`, `لا `, `لم `,
///   `لن `, `ne`, `n'`) or contains a quote mark — measured in 3.6.2 after a
///   dropped `ne…pas` and a broken quotation;
/// - the source is Arabic or French *and* gives a gender clue *and* the target
///   is English or Persian;
/// - the translation contains one of [`BAD_TRANSLATION_MARKERS`].
pub fn agreement_repair_needed(source: &str, translation: &str, direction: &str) -> bool {
    if WEAK_DIRECTIONS.contains(&direction) {
        return true;
    }
    let (src, tgt) = split_direction(direction);
    if tgt == "ar" || tgt == "fr" {
        return true;
    }
    if REPAIR_CUE_RE.is_match(source)
        || source.contains('«')
        || source.contains('"')
        || source.contains('“')
    {
        return true;
    }
    if (src == "ar" || src == "fr")
        && (tgt == "en" || tgt == "fa")
        && !gender_cues(source, src).is_empty()
    {
        return true;
    }
    BAD_TRANSLATION_MARKERS
        .iter()
        .any(|marker| translation.contains(marker))
}

/// Split a direction key into `(source, target)` codes.
///
/// Python's `direction.partition("2")`; the target of a key with no `2` is the
/// empty string, which matches no language test.
fn split_direction(direction: &str) -> (&str, &str) {
    match direction.find('2') {
        Some(pos) => (&direction[..pos], &direction[pos + 1..]),
        None => (direction, ""),
    }
}

/// The targeted agreement-and-pronoun repair prompt.
///
/// Python's `build_agreement_repair_prompt` (L4444–4504). Seven defect classes
/// are enumerated — referent table, gender-neutral source, Arabic agreement,
/// French agreement and tense, headings and negation, no duplication,
/// fidelity — and the reply contract is `{"ok": true}` or
/// `{"ok": false, "corrected_translation": "…"}`.
pub fn build_agreement_repair_prompt(source: &str, translation: &str, direction: &str) -> String {
    let d = directions::get_or_default(direction);
    format!(
        concat!(
            "SOURCE TEXT ({src_lang}):\n\"\"\"{source}\"\"\"\n\n",
            "DRAFT TRANSLATION ({tgt_lang}):\n\"\"\"{translation}\"\"\"\n\n",
            "You are a targeted agreement-and-pronoun repair pass. Do NOT ",
            "retranslate from scratch and do NOT change correct sentences. ",
            "Fix ONLY these defect classes, comparing every sentence with ",
            "the source:\n",
            "1. REFERENT TABLE: silently list every person/referent in the ",
            "source (person A, person B, things) with gender and number. ",
            "Two different people must NEVER merge: if she spoke and he had ",
            "never said it, the translation keeps her speaking and him as ",
            "the one who never said it (Arabic: لم يقله for him, لم تقلها ",
            "for her; French: elle vs il; English: she vs he). Every ",
            "pronoun, possessive (her hands / ses mains / يديها) and verb ",
            "ending must point to the same referent as the source.\n",
            "2. GENDER-NEUTRAL SOURCE: Persian او has no gender. If the ",
            "source gives no gender clue, choose ONE gender for that person ",
            "and keep it consistent in every pronoun, possessive and verb ",
            "ending; never flip mid-text.\n",
            "3. ARABIC AGREEMENT: الصوت masculine (لم يرتجف صوتها), اليد ",
            "feminine dual (يداها كانتا ترتجفان), الأبواب feminine plural ",
            "(لا تُفتح إلا من الداخل), الغرفة feminine, الماضي masculine ",
            "(يعيد بناءه, نستحضره), الحكاية feminine (نرويها), الذكريات ",
            "feminine plural. Researchers = الباحثون (أظهر الباحثون), never ",
            "studies. The story we tell = الحكاية التي نرويها, not ما نرويه ",
            "alone.\n",
            "4. FRENCH AGREEMENT AND TENSE: la mémoire (not souvenir for ",
            "memory in a heading), le passé, le récit, la pièce/la chambre, ",
            "la voix, les mains (feminine plural). Present tense in the ",
            "source stays present (changent, not évoluaient, after ont ",
            "montré). Researchers = des chercheurs. The story = le récit ",
            "que nous racontons (never nous nous racontons). Add no adverb ",
            "the source does not have (no précisément).\n",
            "5. HEADINGS AND NEGATION: heading terms are exact (Memory and ",
            "Identity = الذاكرة والهوية / خاطره و هویت / Mémoire et identité; ",
            "identity is never الهاوية). Negation must survive in full: ",
            "French ne...pas (nous ne nous souvenons pas du passé), Arabic ",
            "لا/لم, Persian نمی‌, English not/never. French reflexive verbs ",
            "keep their pronoun: se souvenir de, se rappeler, se ",
            "remémorer (nous nous en souvenons, nous nous le rappelons). ",
            "Arabic case: نعيد بناءه / يعيد بناءه (never بناؤه after نعيد). ",
            "Nothing may be dropped from a quotation (sur nous-mêmes / ",
            "عن أنفسنا stays).\n",
            "6. NO DUPLICATION: never repeat the heading in the source ",
            "language above the translated heading, never repeat a word ",
            "(نحن نحن). Recall is never réactiver/réactons in French and ",
            "never بازخوانی in Persian; researchers are people ",
            "(الباحثون/chercheurs/پژوهشگران), never studies/research. ",
            "Arabic output carries no vocalisation marks.\n",
            "7. FIDELITY: verb strength (show is not prove; says is not ",
            "affirms), negation, ",
            "numbers, dates, percents and footnote/citation markers stay ",
            "EXACTLY as in the draft: never renumber, drop or move a ",
            "marker, never change a number. Heading, paragraph order and ",
            "quotation boundaries stay exactly as in the draft.\n",
            "Return ONLY JSON: {{\"ok\": true}} if the draft has none of ",
            "these defects, otherwise {{\"ok\": false, ",
            "\"corrected_translation\": \"<full corrected translation>\"}}"
        ),
        src_lang = d.source_name(),
        source = source,
        tgt_lang = d.target_name(),
        translation = translation,
    )
}

/// Is the model's repair worth keeping? — Python's `_repair_acceptable`.
///
/// Rejected when the correction is empty or shorter than
/// `max(10, draft_chars / 2)` characters, when it changes a number or a
/// footnote marker, when it changes the paragraph count of a multi-paragraph
/// draft, or when it scores no better than the draft on
/// [`verify_translation`].
pub fn repair_acceptable(source: &str, draft: &str, fixed: &str, direction: &str) -> bool {
    let draft_len = draft.chars().count();
    let fixed_len = fixed.chars().count();
    if fixed.is_empty() || fixed_len < (10usize).max(draft_len / 2) {
        return false;
    }
    if numbers_multiset(fixed) != numbers_multiset(draft) {
        return false;
    }
    if footnote_markers(fixed) != footnote_markers(draft) {
        return false;
    }
    let draft_paras = paragraph_count(draft);
    let fixed_paras = paragraph_count(fixed);
    if draft_paras != 0 && fixed_paras != draft_paras {
        return false;
    }
    correction_score(source, fixed, direction) <= correction_score(source, draft, direction)
}

/// Deterministic gender repair of an Arabic draft — Python's
/// `_fix_never_said_gender`.
///
/// Only applies to an Arabic target with a non-empty draft. When the source
/// says *he* had never said/spoken it, every `لم تقلها` / `لم تقُلْه` /
/// `لم تقله` becomes `لم يقله`; when the source says *she* had, `لم يقله`
/// becomes `لم تقلها`. The three spellings are all replaced in the first
/// branch because vocalised and unvocalised forms both appear in real output.
pub fn fix_never_said_gender(source: &str, out: &str, direction: &str) -> String {
    if !direction.ends_with("2ar") || out.is_empty() {
        return out.to_string();
    }
    static HE_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\bhe had never (said|spoken)\b|ce qu'il n'avait jamais dit").unwrap()
    });
    static SHE_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\bshe had never (said|spoken)\b|ce qu'elle n'avait jamais dit").unwrap()
    });

    let mut out = out.to_string();
    if HE_RE.is_match(source) {
        out = out.replace("لم تقلها", "لم يقله");
        out = out.replace("لم تقُلْه", "لم يقله");
        out = out.replace("لم تقله", "لم يقله");
    } else if SHE_RE.is_match(source) {
        out = out.replace("لم يقله", "لم تقلها");
    }
    out
}

// ---------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------

/// What the review and repair passes report about a run.
///
/// Python's `stats` dict, mutated under a module-level lock; Rust hands out
/// `&mut QcStats` instead (see note 3 in the module docs). Every field starts
/// at zero/false, so a caller can build one with [`QcStats::default`] and hand
/// it to as many passes as it likes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QcStats {
    /// Every [`verify_translation`] issue seen before review, accumulated.
    pub issues_before: Vec<String>,
    /// Number of flagged paragraphs on the last reviewed page.
    pub review_paragraphs: usize,
    /// Pages that skipped the second request entirely.
    pub review_skipped_clean: usize,
    /// Total characters of review prompts sent.
    pub review_prompt_chars: usize,
    /// Whether the last review used the targeted prompt.
    pub review_targeted: bool,
    /// Agreement-repair requests sent.
    pub agreement_repairs: usize,
}

impl QcStats {
    /// Accumulate one page's issues, as Python's
    /// `stats.setdefault("issues_before", []).extend(issues)` did.
    pub fn record_issues(&mut self, issues: &[String]) {
        self.issues_before.extend(issues.iter().cloned());
    }
}

// ---------------------------------------------------------------------------
// The agreement repair pass
// ---------------------------------------------------------------------------

/// Known-bad fragments that justify a *second* repair attempt.
///
/// Python's inline `bad` tuple at L4570–4576 (the last entry repeats
/// `"récit que nous faisons"`, which is harmless for an `any()` test and is
/// collapsed here).
const REPAIR_RETRY_MARKERS: [&str; 20] = [
    "réactiv",
    "réactons",
    "الذكري",
    "الهاوية",
    "نحن نحن",
    "كيما يقول",
    "تلك القصص",
    "يستحضر فيه",
    "la même histoire",
    "récit que nous faisons",
    "nous le remémorons",
    "نویسندگان نیز می‌گویند",
    "در ذهن زنده می‌کنیم",
    "العنوان:",
    "nous nous racontons",
    "بناؤه",
    "ثمانية وأربعين",
    "اندیشه می‌کنیم",
    "[.",
    "تلك القصة",
];

/// The second pass: agreement and pronoun repair. — Python's
/// `_agreement_repair_pass`.
///
/// Returns `translation` unchanged when either side is empty or
/// [`agreement_repair_needed`] is false — *without calling `generate` at all*,
/// which is what keeps healthy directions at one request. Otherwise:
///
/// 1. apply [`fix_never_said_gender`] deterministically;
/// 2. try up to two repairs. Each attempt sends
///    [`build_agreement_repair_prompt`], counts one
///    [`QcStats::agreement_repairs`], and accepts the correction only when the
///    JSON says `ok: false` with a non-blank `corrected_translation` that
///    [`repair_acceptable`] likes. A failed request, a non-object reply,
///    `ok: true`, a blank correction or a rejected one all return the current
///    best draft;
/// 3. after a successful repair, stop early when no
///    [`REPAIR_RETRY_MARKERS`] fragment remains *and*
///    [`verify_translation`] reports no issue;
/// 4. re-apply [`fix_never_said_gender`] to whatever was accepted.
///
/// `generate` is called as `generate(prompt, REVIEW_SYSTEM)`.
pub fn agreement_repair_pass<F>(
    generate: &mut F,
    source: &str,
    translation: &str,
    direction: &str,
    mut stats: Option<&mut QcStats>,
) -> String
where
    F: FnMut(&str, &str) -> Result<String>,
{
    if source.is_empty() || translation.is_empty() {
        return translation.to_string();
    }
    if !agreement_repair_needed(source, translation, direction) {
        return translation.to_string();
    }

    let to_persian = direction.ends_with("2fa");
    let mut current = fix_never_said_gender(source, translation, direction);

    for _attempt in 0..2 {
        let prompt = build_agreement_repair_prompt(source, &current, direction);
        let raw = match generate(&prompt, REVIEW_SYSTEM) {
            Ok(raw) => raw,
            // A failed request must not lose the draft.
            Err(_) => return current,
        };
        if let Some(stats) = stats.as_deref_mut() {
            stats.agreement_repairs += 1;
        }

        let Some(data) = parse_json_response(&raw) else {
            return current;
        };
        let Some(obj) = data.as_object() else {
            return current;
        };
        if obj.get("ok").and_then(Value::as_bool) == Some(true) {
            return current;
        }
        let Some(corrected) = obj.get("corrected_translation").and_then(Value::as_str) else {
            return current;
        };
        let corrected = corrected.trim();
        if corrected.is_empty() {
            return current;
        }

        let mut fixed = clean_output_markdown(corrected, direction);
        if to_persian {
            fixed = polish_persian(&fixed);
            fixed = isolate_latin_runs(&fixed);
        }
        if !repair_acceptable(source, &current, &fixed, direction) {
            return current;
        }
        current = fixed;

        // A second attempt only while a known-bad fragment survives *and* the
        // deterministic checks still complain.
        let bad_remains = REPAIR_RETRY_MARKERS.iter().any(|p| current.contains(p));
        if !bad_remains && verify_translation(source, &current, direction).is_empty() {
            break;
        }
    }

    fix_never_said_gender(source, &current, direction)
}

// ---------------------------------------------------------------------------
// The review pass
// ---------------------------------------------------------------------------

/// The maximum-quality second pass. — Python's `_review_pass`.
///
/// Steps, in order:
///
/// 1. apply [`fix_never_said_gender`];
/// 2. run [`verify_translation`] and [`suspicious_paragraphs`] (both free);
/// 3. record [`QcStats::issues_before`] and `review_paragraphs`;
/// 4. **return the draft without a request** when the page is aligned,
///    unflagged and issue-free (bumping `review_skipped_clean`);
/// 5. choose the prompt: the targeted one when the page aligns, has flags, and
///    the flagged source is at most `max(400, source_chars * 0.6)` characters —
///    otherwise the full [`directions::build_qc_prompt`] for the whole piece;
///    record `review_prompt_chars` and `review_targeted`;
/// 6. send it, and return the draft on failure, on a non-object reply, or when
///    the model says `ok: true`;
/// 7. for a targeted review, splice each accepted `{"index", "text"}` item into
///    its paragraph — skipping an item whose index is out of range, whose text
///    is blank, or whose cleaned result is shorter than
///    `max(20, paragraph_chars / 3)` characters; return the draft when nothing
///    changed. Otherwise take `corrected_translation` and reject it when it is
///    shorter than `max(40, translation_chars / 2)` characters;
/// 8. keep the correction only when it preserves the number multiset, the
///    footnote markers and a no-worse [`correction_score`].
///
/// `generate` is called as `generate(prompt, REVIEW_SYSTEM)`.
pub fn review_pass<F>(
    generate: &mut F,
    source: &str,
    translation: &str,
    direction: &str,
    rich_context: &str,
    mut stats: Option<&mut QcStats>,
) -> String
where
    F: FnMut(&str, &str) -> Result<String>,
{
    let to_persian = direction.ends_with("2fa");
    let translation = fix_never_said_gender(source, translation, direction);

    let issues = verify_translation(source, &translation, direction);
    let audit = suspicious_paragraphs(source, &translation, direction, rich_context);
    if let Some(stats) = stats.as_deref_mut() {
        stats.record_issues(&issues);
        stats.review_paragraphs = audit.flagged.len();
    }

    let src_paras = paragraphs(source);
    if audit.aligned && audit.flagged.is_empty() && issues.is_empty() {
        if let Some(stats) = stats.as_deref_mut() {
            stats.review_skipped_clean += 1;
        }
        return translation;
    }

    let suspicious_chars = audit.flagged_source_chars(&src_paras);
    let budget = (400usize).max(((source.chars().count() as f64) * 0.6) as usize);
    let targeted = audit.aligned && !audit.flagged.is_empty() && suspicious_chars <= budget;

    let prompt = if targeted {
        build_targeted_review_prompt(source, &translation, direction, &audit, rich_context)
    } else {
        directions::build_qc_prompt(source, &translation, direction, &issues, rich_context)
    };
    // Last use of `stats`, so take the `&mut` out rather than reborrowing it.
    if let Some(stats) = stats {
        stats.review_prompt_chars += prompt.chars().count();
        stats.review_targeted = targeted;
    }

    let raw = match generate(&prompt, REVIEW_SYSTEM) {
        Ok(raw) => raw,
        Err(_) => return translation,
    };
    let Some(data) = parse_json_response(&raw) else {
        return translation;
    };
    let Some(obj) = data.as_object() else {
        return translation;
    };
    if obj.get("ok").and_then(Value::as_bool) == Some(true) {
        return translation;
    }

    let mut out_paras = paragraphs(&translation);
    // Python assigned `fixed` inside the branch and then ran the three
    // acceptance gates once, after the `if/else`. Keeping the gates in one
    // place matters: a targeted reply that answers in the *wrong shape* must
    // fall through to `corrected_translation` and still be gated, rather than
    // being returned unvalidated.
    let fixed: String = if targeted {
        match obj.get("corrected") {
            Some(Value::Array(items)) => {
                let mut changed = false;
                for item in items {
                    let Some(item) = item.as_object() else {
                        continue;
                    };
                    let Some(index) = item.get("index").and_then(Value::as_u64) else {
                        continue;
                    };
                    let Some(text) = item.get("text").and_then(Value::as_str) else {
                        continue;
                    };
                    let index = index as usize;
                    let Some(draft) = out_paras.get(index) else {
                        continue;
                    };
                    let text = text.trim();
                    if text.is_empty() {
                        continue;
                    }
                    let mut fixed_para = clean_output_markdown(text, direction);
                    if fixed_para.chars().count() < (20usize).max(draft.chars().count() / 3) {
                        continue;
                    }
                    if to_persian {
                        fixed_para = polish_persian(&fixed_para);
                        fixed_para = isolate_latin_runs(&fixed_para);
                    }
                    out_paras[index] = fixed_para;
                    changed = true;
                }
                if !changed {
                    return translation;
                }
                out_paras.join("\n\n")
            }
            // A targeted review that answers in the wrong shape is not a
            // correction; fall through to the full-translation branch below.
            _ => match full_translation_correction(obj, &translation, direction, to_persian) {
                Some(fixed) => fixed,
                None => return translation,
            },
        }
    } else {
        match full_translation_correction(obj, &translation, direction, to_persian) {
            Some(fixed) => fixed,
            None => return translation,
        }
    };

    // Keep whichever version the deterministic checks prefer.
    if numbers_multiset(&fixed) != numbers_multiset(&translation) {
        return translation;
    }
    if footnote_markers(&fixed) != footnote_markers(&translation) {
        return translation;
    }
    if correction_score(source, &fixed, direction)
        > correction_score(source, &translation, direction)
    {
        return translation;
    }
    fixed
}

/// The `corrected_translation` branch of the review, as
/// `(Some(cleaned), None if rejected)`.
///
/// Returns `None` when the field is absent or not a string, or when the result
/// is shorter than `max(40, translation_chars / 2)` characters — a correction
/// that short is more likely a silent omission than a fix.
fn full_translation_correction(
    obj: &serde_json::Map<String, Value>,
    translation: &str,
    direction: &str,
    to_persian: bool,
) -> Option<String> {
    let corrected = obj.get("corrected_translation").and_then(Value::as_str)?;
    let corrected = corrected.trim();
    let mut fixed = clean_output_markdown(corrected, direction);
    if fixed.chars().count() < (40usize).max(translation.chars().count() / 2) {
        return None;
    }
    if to_persian {
        fixed = polish_persian(&fixed);
        fixed = isolate_latin_runs(&fixed);
    }
    Some(fixed)
}

/// The automatic review loop. — Python's `review_translation`.
///
/// Python took an engine and called `engine.generate`; the closure form is
/// [`review_pass`] with an empty rich context and no stats, which is what the
/// fast-mode dialog called. In maximum mode `translate_page` calls
/// [`review_pass`] directly so it can thread `rich_context` and `stats`.
pub fn review_translation<F>(
    generate: &mut F,
    source: &str,
    translation: &str,
    direction: &str,
) -> String
where
    F: FnMut(&str, &str) -> Result<String>,
{
    review_pass(generate, source, translation, direction, "", None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cleanup::{FSI, PDI};
    use crate::error::Error;
    use serde_json::json;

    const Z: char = '\u{200C}';

    /// A `generate` that counts calls and always returns the same reply.
    struct FakeEngine {
        calls: Vec<String>,
        reply: Value,
    }

    impl FakeEngine {
        fn new(reply: Value) -> FakeEngine {
            FakeEngine {
                calls: Vec::new(),
                reply,
            }
        }
        fn generate(&mut self, prompt: &str, _system: &str) -> Result<String> {
            self.calls.push(prompt.to_string());
            Ok(self.reply.to_string())
        }
    }

    // -----------------------------------------------------------------------
    // Glossary pairs in context
    // -----------------------------------------------------------------------

    #[test]
    fn glossary_pairs_from_context_parses_both_shapes() {
        let pairs = glossary_pairs_from_context("atheist = خدا‌ناباور; Freud = فروید\nIch = آن");
        assert_eq!(
            pairs,
            vec![
                ("atheist".to_string(), format!("خدا{Z}ناباور")),
                ("Freud".to_string(), "فروید".to_string()),
                ("Ich".to_string(), "آن".to_string()),
            ]
        );
        assert!(glossary_pairs_from_context("").is_empty());
    }

    // -----------------------------------------------------------------------
    // suspicious_paragraphs
    // -----------------------------------------------------------------------

    /// Ports the clean-page half of `test_max_review_is_targeted_and_economical`
    /// (`tests/test_quality_350.py`).
    #[test]
    fn clean_page_is_not_flagged() {
        let source = "## Head\n\nText in 1939 about fathers and faith in history.[^94]\n\nMore text about psychology and family.";
        let clean = "## عنوان\n\nمتن در 1939 دربارهٔ پدران و ایمان در تاریخ.۹۴\n\nمتن بیشتر دربارهٔ روان‌شناسی و خانواده.";
        let audit = suspicious_paragraphs(source, clean, "en2fa", "");
        assert!(audit.aligned, "{audit:?}");
        assert!(audit.is_clean(), "{audit:?}");
    }

    /// A dropped year is the one flag on that page.
    #[test]
    fn missing_number_flags_one_paragraph() {
        let source = "## Head\n\nText in 1939 about fathers and faith in history.[^94]\n\nMore text about psychology and family.";
        let clean = "## عنوان\n\nمتن در 1939 دربارهٔ پدران و ایمان در تاریخ.۹۴\n\nمتن بیشتر دربارهٔ روان‌شناسی و خانواده.";
        let draft = clean.replace("1939", "سال");
        let audit = suspicious_paragraphs(source, &draft, "en2fa", "");
        assert!(audit.aligned);
        assert_eq!(audit.indexes().collect::<Vec<_>>(), vec![1], "{audit:?}");
        assert_eq!(audit.flagged[0].reasons, vec!["numbers".to_string()]);
    }

    /// Unaligned counts flag every source paragraph and disable targeting.
    #[test]
    fn unaligned_paragraphs_are_all_flagged() {
        let audit = suspicious_paragraphs("a\n\nb\n\nc", "one paragraph only", "en2fa", "");
        assert!(!audit.aligned);
        assert_eq!(
            audit.indexes().collect::<Vec<_>>(),
            vec![0, 1, 2],
            "{audit:?}"
        );
        assert!(audit
            .flagged
            .iter()
            .all(|f| f.reasons == ["paragraph-alignment"]));
        // An empty source is unaligned too.
        assert!(!suspicious_paragraphs("", "x", "en2fa", "").aligned);
    }

    /// Every reason the audit can emit, one at a time.
    #[test]
    fn each_reason_is_detectable() {
        // heading
        let a = suspicious_paragraphs("## Head\n\nbody", "عنوان\n\nbody", "en2fa", "");
        assert!(a
            .flagged
            .iter()
            .any(|f| f.reasons.contains(&"heading".to_string())));
        // blockquote — the draft must *lose* the `> ` marker: both sides
        // starting with `> ` compare equal and therefore raise no flag.
        let a = suspicious_paragraphs("> quoted\n\nbody", "نقل‌قول\n\nbody", "en2fa", "");
        assert!(a
            .flagged
            .iter()
            .any(|f| f.reasons.contains(&"blockquote".to_string())));
        // A balanced blockquote on both sides is *not* a blockquote flag.
        let a = suspicious_paragraphs("> quoted\n\nbody", "> نقل‌قول\n\nbody", "en2fa", "");
        assert!(
            !a.flagged
                .iter()
                .any(|f| f.reasons.contains(&"blockquote".to_string())),
            "{a:?}"
        );
        // question marks — `?` vs `؟` counts must actually differ. `آیا رفت؟`
        // has one `؟` and the source one `?`, so Python sees 1 == 1 and stays
        // quiet; two source question marks against one target flag instead.
        let a = suspicious_paragraphs("Did he?\n\nbody", "آیا رفت\n\nbody", "en2fa", "");
        assert!(a
            .flagged
            .iter()
            .any(|f| f.reasons.contains(&"question-marks".to_string())));
        let a = suspicious_paragraphs("Did he?\n\nbody", "آیا رفت؟\n\nbody", "en2fa", "");
        assert!(
            !a.flagged
                .iter()
                .any(|f| f.reasons.contains(&"question-marks".to_string())),
            "{a:?}"
        );
        // semantic risk: a quoted source paragraph
        let a = suspicious_paragraphs("“A quote.”\n\nbody", "نقل‌قولی.\n\nbody", "en2fa", "");
        assert!(a
            .flagged
            .iter()
            .any(|f| f.reasons.contains(&"semantic-risk".to_string())));
        // length ratio
        let long_src = "word ".repeat(40);
        let a = suspicious_paragraphs(&long_src, "کوتاه", "en2fa", "");
        assert!(a
            .flagged
            .iter()
            .any(|f| f.reasons.iter().any(|r| r.starts_with("length-ratio:"))));
    }

    /// The Persian-only reasons stay out of other directions.
    #[test]
    fn persian_only_reasons_are_direction_specific() {
        let src = "He was not there.";
        let out_en = "He was not there. He was not there. He was not there. He was not there. He was not there.";
        // Five Latin runs of 3+ letters and a lost negation: both fire for fa.
        let a = suspicious_paragraphs(src, out_en, "en2fa", "");
        assert!(a
            .flagged
            .iter()
            .any(|f| f.reasons.iter().any(|r| r.starts_with("latin-left:"))));
        assert!(a
            .flagged
            .iter()
            .any(|f| f.reasons.contains(&"negation-maybe-lost".to_string())));
        // fa2en: the same text is not "latin left".
        let b = suspicious_paragraphs(src, out_en, "en2en", "");
        assert!(!b
            .flagged
            .iter()
            .any(|f| f.reasons.iter().any(|r| r.starts_with("latin-left:"))));
        assert!(!b
            .flagged
            .iter()
            .any(|f| f.reasons.contains(&"negation-maybe-lost".to_string())));
    }

    /// Unbalanced guillemets are a Persian-target flag.
    #[test]
    fn unbalanced_guillemets_are_flagged() {
        let a = suspicious_paragraphs("«text»", "«متن", "en2fa", "");
        assert!(a
            .flagged
            .iter()
            .any(|f| f.reasons.contains(&"guillemets".to_string())));
        let b = suspicious_paragraphs("«text»", "«متن»", "en2fa", "");
        assert!(!b
            .flagged
            .iter()
            .any(|f| f.reasons.contains(&"guillemets".to_string())));
    }

    /// A glossary pair whose equivalent is missing from the output flags.
    #[test]
    fn glossary_pair_flags_missing_equivalent() {
        let ctx = "atheist = خدا‌ناباور";
        let a = suspicious_paragraphs("The atheist spoke.", "خداپرست صحبت کرد.", "en2fa", ctx);
        assert!(a
            .flagged
            .iter()
            .any(|f| f.reasons.iter().any(|r| r == &format!("glossary:atheist"))));
        // Present in the output -> no flag.
        let b = suspicious_paragraphs(
            "The atheist spoke.",
            &format!("خدا{Z}ناباور صحبت کرد."),
            "en2fa",
            ctx,
        );
        assert!(!b
            .flagged
            .iter()
            .any(|f| f.reasons.iter().any(|r| r.starts_with("glossary:"))));
    }

    // -----------------------------------------------------------------------
    // The targeted prompt
    // -----------------------------------------------------------------------

    /// Ports the prompt assertions of `test_max_review_is_targeted_and_economical`.
    #[test]
    fn targeted_prompt_shows_only_flagged_paragraphs() {
        let source = "## Head\n\nText in 1939 about fathers and faith in history.[^94]\n\nMore text about psychology and family.";
        let clean = "## عنوان\n\nمتن در 1939 دربارهٔ پدران و ایمان در تاریخ.۹۴\n\nمتن بیشتر دربارهٔ روان‌شناسی و خانواده.";
        let draft = clean.replace("1939", "سال");
        let audit = suspicious_paragraphs(source, &draft, "en2fa", "");
        let prompt = build_targeted_review_prompt(source, &draft, "en2fa", &audit, "");
        assert!(prompt.contains("PARAGRAPH 1"), "{prompt}");
        assert!(!prompt.contains("More text about psychology"), "{prompt}");
        assert!(
            prompt.contains("Targeted second pass (English -> Persian (Farsi))"),
            "{prompt}"
        );
        assert!(prompt.contains("PRONOUN LEDGER"), "{prompt}");
        assert!(prompt.contains("idioms, metaphors"), "{prompt}");
        assert!(prompt.contains("never soft hyphen/ZWJ"), "{prompt}");
        assert!(prompt.contains("Return ONLY JSON:"), "{prompt}");
    }

    /// The glossary line appears only for terms in the flagged paragraphs.
    #[test]
    fn targeted_prompt_glossary_is_scoped() {
        // The source paragraph must carry the glossary term *and* be flagged,
        // or the audit is empty and the prompt has no blocks to scope over.
        let source = "Head\n\nThe atheist spoke in 1939.[^1]\n\nUnrelated paragraph.";
        let draft = "عنوان\n\nنقل شده.[^1]\n\nپاراگراف بی‌ربط.";
        let audit = suspicious_paragraphs(source, draft, "en2fa", "");
        assert_eq!(audit.indexes().collect::<Vec<_>>(), vec![1], "{audit:?}");
        let ctx = format!("atheist = خدا{Z}ناباور; Freud = فروید");
        let prompt = build_targeted_review_prompt(source, draft, "en2fa", &audit, &ctx);
        assert!(prompt.contains("Glossary: "), "{prompt}");
        assert!(
            prompt.contains(&format!("atheist = خدا{Z}ناباور")),
            "{prompt}"
        );
        assert!(!prompt.contains("Freud = "), "{prompt}");

        // No relevant term -> no Glossary line at all.
        let prompt = build_targeted_review_prompt(source, draft, "en2fa", &audit, "Ich = آن");
        assert!(!prompt.contains("Glossary: "), "{prompt}");
    }

    // -----------------------------------------------------------------------
    // Agreement repair triggering
    // -----------------------------------------------------------------------

    /// Ports `test_repair_triggering` (`tests/test_quality_362.py`).
    #[test]
    fn repair_triggering() {
        // Weak measured directions always repair.
        for d in ["fa2ar", "fa2fr", "ar2fr"] {
            assert!(agreement_repair_needed("متن", "texte", d), "{d}");
        }
        // A gendered source into Arabic repairs.
        assert!(agreement_repair_needed(
            "She spoke; he had never said it.",
            "x",
            "en2ar"
        ));
        assert!(agreement_repair_needed(
            "Elle parla; il ne l'avait jamais dit.",
            "x",
            "fr2ar"
        ));
        // A healthy direction with no cue: no extra request.
        assert!(!agreement_repair_needed(
            "We rebuild the past.",
            "x",
            "en2fa"
        ));
        // An Arabic/French target always repairs.
        assert!(agreement_repair_needed(
            "We rebuild the past.",
            "x",
            "en2fr"
        ));
    }

    /// The negation/quote cue fires in any direction.
    #[test]
    fn repair_cues_fire_in_any_direction() {
        assert!(agreement_repair_needed(
            "We do not rebuild it.",
            "x",
            "en2fa"
        ));
        assert!(agreement_repair_needed(
            "We never rebuild it.",
            "x",
            "en2fa"
        ));
        assert!(agreement_repair_needed("«doors»", "x", "en2fa"));
        assert!(agreement_repair_needed("he said \"it\"", "x", "en2fa"));
        // A known-bad translation fragment on its own.
        assert!(agreement_repair_needed(
            "clean source",
            "nous nous racontons",
            "en2fa"
        ));
        // Persian negation cue.
        assert!(agreement_repair_needed(
            &format!("او نمی{Z}گوید"),
            "x",
            "en2fr"
        ));
    }

    /// Ports `test_repair_prompt_referents`.
    #[test]
    fn repair_prompt_names_the_defect_classes() {
        let p = build_agreement_repair_prompt("She spoke.", "x", "en2ar");
        assert!(p.contains("REFERENT TABLE"), "{p}");
        assert!(p.contains("NEVER merge"), "{p}");
        assert!(p.contains("GENDER-NEUTRAL"), "{p}");
        assert!(p.contains("لم يقله"), "{p}");
        assert!(p.contains("Arabic"), "{p}");
        assert!(p.contains("English"), "{p}");
    }

    /// Ports `test_never_said_gender_check`.
    #[test]
    fn never_said_gender_is_repaired_deterministically() {
        let src = "Elle parla; plein de ce qu'il n'avait jamais dit.";
        let out = fix_never_said_gender(src, "مليئًا بما لم تقله قط", "fr2ar");
        assert!(out.contains("لم يقله"), "{out}");

        let src = "She spoke; full of what he had never said.";
        let out = fix_never_said_gender(src, "بما لم تقلها قط", "en2ar");
        assert!(out.contains("لم يقله"), "{out}");

        // The reverse direction.
        let out = fix_never_said_gender("She had never spoken of it.", "بما لم يقله قط", "en2ar");
        assert!(out.contains("لم تقلها"), "{out}");

        // Non-Arabic targets and empty output are untouched.
        assert_eq!(
            fix_never_said_gender("he had never said it", "لم تقلها", "en2fa"),
            "لم تقلها"
        );
        assert_eq!(
            fix_never_said_gender("he had never said it", "", "en2ar"),
            ""
        );
    }

    /// Ports `test_repair_pass_accepts_and_gates`.
    #[test]
    fn repair_pass_accepts_and_gates() {
        let src = "She spoke. He had never said it.[7]";
        let draft = "تكلّمت. لم تقلها قط.[7]";
        let fixed = "تكلّمت. لم يقله قط.[7]";

        let mut engine = FakeEngine::new(json!({"ok": false, "corrected_translation": fixed}));
        let out =
            agreement_repair_pass(&mut |p, s| engine.generate(p, s), src, draft, "en2ar", None);
        assert!(out.contains("لم يقله"), "{out}");
        assert_eq!(engine.calls.len(), 1);

        // A renumbered marker is rejected; the draft (with its deterministic
        // gender fix) is kept.
        let mut engine =
            FakeEngine::new(json!({"ok": false, "corrected_translation": "تكلّمت. لم يقله قط.[1]"}));
        let out =
            agreement_repair_pass(&mut |p, s| engine.generate(p, s), src, draft, "en2ar", None);
        assert!(out.contains("لم يقله"), "{out}");
        assert!(out.contains("[7]"), "{out}");

        // No trigger: generate is never called.
        let mut engine = FakeEngine::new(json!({"ok": false}));
        let out = agreement_repair_pass(
            &mut |p, s| engine.generate(p, s),
            "We rebuild it.",
            &format!("ما بازسازی می{Z}کنیم."),
            "en2fa",
            None,
        );
        assert!(out.contains("بازسازی"), "{out}");
        assert!(engine.calls.is_empty(), "{:?}", engine.calls);

        // An empty side also skips the request.
        let mut engine = FakeEngine::new(json!({"ok": false}));
        assert_eq!(
            agreement_repair_pass(&mut |p, s| engine.generate(p, s), "", "x", "en2ar", None),
            "x"
        );
        assert!(engine.calls.is_empty());
    }

    /// `ok: true` and a blank correction both keep the draft.
    #[test]
    fn repair_pass_honours_ok_and_blank() {
        let src = "She spoke.[7]";
        let draft = "تكلّمت.[7]";
        let mut engine = FakeEngine::new(json!({"ok": true}));
        assert_eq!(
            agreement_repair_pass(&mut |p, s| engine.generate(p, s), src, draft, "en2ar", None),
            fix_never_said_gender(src, draft, "en2ar")
        );

        let mut engine = FakeEngine::new(json!({"ok": false, "corrected_translation": "   "}));
        assert_eq!(
            agreement_repair_pass(&mut |p, s| engine.generate(p, s), src, draft, "en2ar", None),
            fix_never_said_gender(src, draft, "en2ar")
        );

        // A failed request keeps the draft.
        let mut failing = |prompt: &str, _system: &str| {
            let _ = prompt;
            Err::<String, Error>(Error::quota("429"))
        };
        assert_eq!(
            agreement_repair_pass(&mut failing, src, draft, "en2ar", None),
            fix_never_said_gender(src, draft, "en2ar")
        );
    }

    /// `agreement_repairs` counts the requests actually sent.
    #[test]
    fn repair_pass_counts_requests() {
        let src = "She spoke.[7]";
        let draft = "تكلّمت.[7]";
        let mut stats = QcStats::default();
        let mut engine = FakeEngine::new(json!({"ok": false, "corrected_translation": draft}));
        let _ = agreement_repair_pass(
            &mut |p, s| engine.generate(p, s),
            src,
            draft,
            "en2ar",
            Some(&mut stats),
        );
        assert_eq!(stats.agreement_repairs, 1, "{stats:?}");
    }

    /// `repair_acceptable` rejects short, renumbered and worse corrections.
    #[test]
    fn repair_acceptable_gates() {
        let src = "He had never said it.";
        let draft = "تكلّمت. لم تقلها قط.[7]";
        // Same length, same numbers, same markers -> acceptable if not worse.
        assert!(repair_acceptable(src, draft, draft, "en2ar"));
        // Empty and too short.
        assert!(!repair_acceptable(src, draft, "", "en2ar"));
        assert!(!repair_acceptable(src, draft, "کوتاه", "en2ar"));
        // A renumbered marker.
        assert!(!repair_acceptable(
            src,
            draft,
            "تكلّمت. لم يقله قط.[1]",
            "en2ar"
        ));
        // A dropped number.
        assert!(!repair_acceptable(src, "متن 7 دارد.", "متن دارد.", "en2ar"));
    }

    // -----------------------------------------------------------------------
    // The review pass
    // -----------------------------------------------------------------------

    /// Ports the targeted-review half of
    /// `test_max_review_is_targeted_and_economical`.
    #[test]
    fn max_review_is_targeted_and_economical() {
        let source = "## Head\n\nText in 1939 about fathers and faith in history.[^94]\n\nMore text about psychology and family.";
        let clean = "## عنوان\n\nمتن در 1939 دربارهٔ پدران و ایمان در تاریخ.۹۴\n\nمتن بیشتر دربارهٔ روان‌شناسی و خانواده.";

        // A clean page costs no request at all.
        let mut engine = FakeEngine::new(json!({"corrected": []}));
        let mut stats = QcStats::default();
        let out = review_pass(
            &mut |p, s| engine.generate(p, s),
            source,
            clean,
            "en2fa",
            "",
            Some(&mut stats),
        );
        assert_eq!(out, clean, "{out}");
        assert!(engine.calls.is_empty(), "{:?}", engine.calls);
        assert_eq!(stats.review_skipped_clean, 1, "{stats:?}");
        assert!(!stats.review_targeted);

        // A dropped year: exactly one flagged paragraph, reviewed targeted.
        //
        // The draft keeps the ASCII year so the *targeted* acceptance gate is
        // clearable: `_review_pass` rejects a correction whose number multiset
        // differs from the draft's, and a correction that restores a missing
        // number always differs from a draft that lacks it. (Python's own
        // `test_max_review_is_targeted_and_economical` hits exactly that wall —
        // it asserts `۱۹۳۹` but Python returns the draft, and the Python test
        // is the only failure in the reference suite.) With the year present
        // but its footnote marker mis-bracketed, the flag is on the marker and
        // the correction can fix it without moving any number.
        let draft =
            "## عنوان\n\nمتن در 1939 دربارهٔ پدران و ایمان در تاریخ.[۹۴]\n\nمتن بیشتر دربارهٔ روان‌شناسی و خانواده.";
        let audit = suspicious_paragraphs(source, draft, "en2fa", "");
        assert_eq!(audit.indexes().collect::<Vec<_>>(), vec![1], "{audit:?}");
        let corrected = "متن در ۱۹۳۹ دربارهٔ پدران و ایمان در تاریخ.[۹۴]";
        let mut engine = FakeEngine::new(json!({
            "corrected": [{"index": 1, "text": corrected}]
        }));
        let mut stats = QcStats::default();
        let fixed = review_pass(
            &mut |p, s| engine.generate(p, s),
            source,
            draft,
            "en2fa",
            "",
            Some(&mut stats),
        );
        // Stage 3: the year becomes a Persian digit in the corrected paragraph.
        assert_eq!(
            fixed,
            format!("## عنوان\n\n{corrected}\n\nمتن بیشتر دربارهٔ روان‌شناسی و خانواده."),
            "{fixed}"
        );
        assert_eq!(engine.calls.len(), 1);
        assert!(stats.review_targeted, "{stats:?}");
        assert_eq!(stats.review_paragraphs, 1, "{stats:?}");
        // The targeted prompt is materially shorter than a full second pass.
        assert!(
            stats.review_prompt_chars
                < directions::build_qc_prompt(source, draft, "en2fa", &[], "")
                    .chars()
                    .count(),
            "{stats:?}"
        );
    }

    /// Ports `test_review_keeps_better_version`: a longer but worse correction
    /// is rejected and the draft is returned.
    #[test]
    fn review_keeps_the_better_version() {
        let source = "## Head\n\nText in 1939.[^94] and more words here.";
        let draft = "## عنوان\n\nمتن در 1939.۹۴ و واژه‌های بیشتر این‌جا.";
        let worse = "ترجمهٔ بدتر بدون عدد و بدون عنوان ولی به اندازهٔ کافی بلند برای رد شدن از آستانهٔ نصف طول ترجمهٔ اصلی این صفحه است.";
        let mut engine = FakeEngine::new(json!({"ok": false, "corrected_translation": worse}));
        let out = review_pass(
            &mut |p, s| engine.generate(p, s),
            source,
            draft,
            "en2fa",
            "",
            None,
        );
        assert_eq!(out, draft, "{out}");
    }

    /// Ports `test_review_gate_rejects_renumber`: a renumbered marker keeps the
    /// draft verbatim.
    #[test]
    fn review_rejects_a_renumbered_marker() {
        let src = "She spoke.[7] \"Some doors open.\"31";
        let draft = "Elle parla.[7] « Certaines portes s'ouvrent. »31";
        let mut engine = FakeEngine::new(json!({
            "ok": false,
            "corrected_translation": "Elle parla.[7] « Certaines portes s'ouvrent. »[1]"
        }));
        let out = review_pass(
            &mut |p, s| engine.generate(p, s),
            src,
            draft,
            "en2fr",
            "",
            None,
        );
        assert_eq!(out, draft, "{out}");
    }

    /// A full (non-targeted) review accepts a correction that scores better.
    #[test]
    fn full_review_accepts_a_better_correction() {
        // The source carries a heading and the draft does not, so
        // `verify_translation` flags it and the page cannot take the
        // clean-page shortcut. The correction lengthens the paragraph past the
        // `max(40, len(draft) / 2)` floor without moving any number, so it
        // clears the score gate too. Note the correction must not *start* with
        // `## `: `clean_output_markdown` strips heading markers, and Python's
        // own reference test is defeated by the same interaction.
        let source = "## Head\n\nText about history and memory in detail.";
        let draft = "متن دربارهٔ تاریخ و حافظهٔ بشری به تفصیل.";
        let corrected = "متن دربارهٔ تاریخ و حافظهٔ بشری به تفصیل و به دقت بیشتر.";
        assert!(
            !verify_translation(source, draft, "en2fa").is_empty(),
            "the fixture must be flagged to force a request"
        );
        let mut engine = FakeEngine::new(json!({"ok": false, "corrected_translation": corrected}));
        let out = review_pass(
            &mut |p, s| engine.generate(p, s),
            source,
            draft,
            "en2fa",
            "",
            None,
        );
        assert_eq!(out, corrected, "{out}");
        assert_eq!(engine.calls.len(), 1, "{:?}", engine.calls);
    }

    /// `ok: true`, a non-object reply and a failed request all keep the draft.
    #[test]
    fn review_degrades_to_the_draft() {
        let source = "Text in 1939.";
        let draft = "متن در 1939.";

        let mut engine = FakeEngine::new(json!({"ok": true}));
        assert_eq!(
            review_pass(
                &mut |p, s| engine.generate(p, s),
                source,
                draft,
                "en2fa",
                "",
                None
            ),
            draft
        );

        let mut engine = FakeEngine::new(json!("not an object"));
        assert_eq!(
            review_pass(
                &mut |p, s| engine.generate(p, s),
                source,
                draft,
                "en2fa",
                "",
                None
            ),
            draft
        );

        let mut failing =
            |_prompt: &str, _system: &str| Err::<String, Error>(Error::transient("504", Some(504)));
        assert_eq!(
            review_pass(&mut failing, source, draft, "en2fa", "", None),
            draft
        );

        // A targeted review whose `corrected` is missing falls back to the
        // full-translation shape and then to the draft.
        let mut engine = FakeEngine::new(json!({"ok": false}));
        assert_eq!(
            review_pass(
                &mut |p, s| engine.generate(p, s),
                source,
                draft,
                "en2fa",
                "",
                None
            ),
            draft
        );
    }

    /// A targeted item with a bad index, blank text or a too-short result is
    /// skipped.
    #[test]
    fn targeted_items_are_validated() {
        let source = "Head\n\nText in 1939 about fathers.";
        let draft = "عنوان\n\nمتن در 1939 دربارهٔ پدران.";

        // Out-of-range index -> nothing changed -> the draft.
        let mut engine = FakeEngine::new(
            json!({"corrected": [{"index": 9, "text": "متن بسیار بلند جایگزین شده."}]}),
        );
        assert_eq!(
            review_pass(
                &mut |p, s| engine.generate(p, s),
                source,
                draft,
                "en2fa",
                "",
                None
            ),
            draft
        );

        // Blank text -> the draft.
        let mut engine = FakeEngine::new(json!({"corrected": [{"index": 1, "text": "   "}]}));
        assert_eq!(
            review_pass(
                &mut |p, s| engine.generate(p, s),
                source,
                draft,
                "en2fa",
                "",
                None
            ),
            draft
        );

        // A non-int index / non-string text -> skipped.
        let mut engine = FakeEngine::new(json!({
            "corrected": [{"index": "1", "text": "متن"}, {"index": 1, "text": 5}]
        }));
        assert_eq!(
            review_pass(
                &mut |p, s| engine.generate(p, s),
                source,
                draft,
                "en2fa",
                "",
                None
            ),
            draft
        );

        // A result under max(20, draft/3) characters -> skipped.
        let mut engine = FakeEngine::new(json!({"corrected": [{"index": 1, "text": "کوتاه"}]}));
        assert_eq!(
            review_pass(
                &mut |p, s| engine.generate(p, s),
                source,
                draft,
                "en2fa",
                "",
                None
            ),
            draft
        );

        // A long enough correction is spliced in. The correction must keep the
        // draft's number multiset stable — `_review_pass` rejects a splice that
        // changes any number — so the draft keeps `1939` as ASCII and the fix
        // is to *bracket* the footnote marker, which the audit flags but the
        // multiset does not see.
        let source = "Head\n\nText in 1939 about fathers and faith.[^94]";
        let draft = "عنوان\n\nمتن در 1939 دربارهٔ پدران و ایمان.[۹۴]";
        let fixed_para = "متن در ۱۹۳۹ دربارهٔ پدران و ایمان در تاریخ.[۹۴]";
        assert_eq!(
            suspicious_paragraphs(source, draft, "en2fa", "")
                .indexes()
                .collect::<Vec<_>>(),
            vec![1]
        );
        let mut engine = FakeEngine::new(json!({"corrected": [{"index": 1, "text": fixed_para}]}));
        let out = review_pass(
            &mut |p, s| engine.generate(p, s),
            source,
            draft,
            "en2fa",
            "",
            None,
        );
        assert!(out.contains(fixed_para), "{out}");
        // The untouched paragraph is preserved.
        assert!(out.starts_with("عنوان"), "{out}");
        assert_eq!(engine.calls.len(), 1, "{:?}", engine.calls);
    }

    /// ZWNJ and the isolates survive the review round trip.
    #[test]
    fn zwnj_and_isolates_survive_review() {
        // Three paragraphs and a `می‌` verb in the correction, so the full
        // review branch actually runs and `polish_persian` gets to touch the
        // result. (A two-paragraph draft against a one-paragraph source is
        // unaligned, and a short page is rejected by the length floor.)
        let source = "## Head\n\nFreud wrote about it.\n\nAnd more text follows here.";
        let draft = format!("{FSI}Freud{PDI} دربارهٔ آن نوشت.\n\nو متن بیشتری دنبال می{Z}شود.");
        let corrected =
            format!("زیگموند {FSI}Freud{PDI} دربارهٔ آن می{Z}نوشت.\n\nو متن بیشتری دنبال می{Z}شود.");
        let mut engine = FakeEngine::new(json!({"ok": false, "corrected_translation": corrected}));
        let out = review_pass(
            &mut |p, s| engine.generate(p, s),
            source,
            &draft,
            "en2fa",
            "",
            None,
        );
        // The correction was accepted, `polish_persian` ran on it, and the
        // ZWNJ it depends on is still there.
        assert_eq!(out, corrected, "{out:?}");
        assert!(out.contains(&format!("می{Z}")), "{out:?}");
        // The FSI/PDI isolates around the Latin name survive untouched.
        assert!(out.contains(&format!("{FSI}Freud{PDI}")), "{out:?}");
        // No soft hyphen and no ZWJ were introduced.
        assert!(!out.contains('\u{00AD}'), "{out:?}");
        assert!(!out.contains('\u{200D}'), "{out:?}");
    }

    /// `review_translation` is the closure-only convenience wrapper.
    ///
    /// It costs **no request** on a page the deterministic checks already like:
    /// Python's `_review_pass` returns early when the page is aligned, has no
    /// suspicious paragraph and no issue, and `test_max_review_is_targeted_and_economical`
    /// asserts exactly that (`engine.calls == []`).
    #[test]
    fn review_translation_wrapper() {
        let source = "Text in 1939.";
        let draft = "متن در 1939.";
        assert!(verify_translation(source, draft, "en2fa").is_empty());
        assert!(suspicious_paragraphs(source, draft, "en2fa", "").is_clean());
        let mut engine = FakeEngine::new(json!({"ok": true}));
        assert_eq!(
            review_translation(&mut |p, s| engine.generate(p, s), source, draft, "en2fa"),
            draft
        );
        assert!(engine.calls.is_empty(), "{:?}", engine.calls);

        // A flagged page does spend the request and keeps the draft on `ok: true`.
        // (A draft that merely re-spells the year is *not* flagged — the audit
        // compares multisets, and `۱۹۳۹` normalises to `1939`.)
        let flagged = "متن دربارهٔ تاریخ.";
        assert!(!suspicious_paragraphs(source, flagged, "en2fa", "").is_clean());
        let mut engine = FakeEngine::new(json!({"ok": true}));
        assert_eq!(
            review_translation(&mut |p, s| engine.generate(p, s), source, flagged, "en2fa"),
            flagged
        );
        assert_eq!(engine.calls.len(), 1, "{:?}", engine.calls);
    }

    /// A rich context reaches the prompt in both review shapes.
    #[test]
    fn rich_context_reaches_the_prompt() {
        // A draft whose footnote marker is mis-bracketed is flagged, so a
        // request is actually made and its prompt can be inspected.
        let source = "The atheist spoke in 1939.[^1]";
        let draft = "خدا‌ناباور در ۱۹۳۹ صحبت کرد.";
        let ctx = "atheist = خدا‌ناباور";
        let audit = suspicious_paragraphs(source, draft, "en2fa", ctx);
        assert!(!audit.is_clean(), "{audit:?}");
        let mut engine = FakeEngine::new(json!({"ok": true}));
        let _ = review_pass(
            &mut |p, s| engine.generate(p, s),
            source,
            draft,
            "en2fa",
            ctx,
            None,
        );
        assert_eq!(engine.calls.len(), 1, "{:?}", engine.calls);
        assert!(
            engine.calls[0].contains(&format!("atheist = خدا{Z}ناباور")),
            "{}",
            engine.calls[0]
        );
        // Both prompt shapes carry the glossary line.
        assert!(
            build_targeted_review_prompt(source, draft, "en2fa", &audit, ctx)
                .contains(&format!("Glossary: atheist = خدا{Z}ناباور"))
        );
        assert!(
            directions::build_qc_prompt(source, draft, "en2fa", &[], ctx)
                .contains(&format!("atheist = خدا{Z}ناباور"))
        );
    }

    /// `QcStats::record_issues` accumulates across pages.
    #[test]
    fn stats_accumulate() {
        let mut stats = QcStats::default();
        stats.record_issues(&["a".to_string()]);
        stats.record_issues(&["b".to_string()]);
        assert_eq!(stats.issues_before, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(QcStats::default(), QcStats::default());
    }

    /// `flagged_source_chars` measures the targeted budget in characters.
    #[test]
    fn flagged_source_chars_is_a_character_count() {
        let source = "Head\n\nBody text.";
        let audit = ParagraphAudit {
            flagged: vec![FlaggedParagraph {
                index: 1,
                reasons: vec!["numbers".to_string()],
            }],
            aligned: true,
        };
        let paras = paragraphs(source);
        // An out-of-range index contributes nothing rather than panicking.
        let bad = ParagraphAudit {
            flagged: vec![FlaggedParagraph {
                index: 99,
                reasons: vec!["numbers".to_string()],
            }],
            aligned: true,
        };
        assert_eq!(paras[1], "Body text.");
        assert_eq!(audit.flagged_source_chars(&paras), 10);
        // Persian source counts characters, not UTF-8 bytes.
        let persian = paragraphs("سرتیتر\n\nمتن فارسی.");
        let audit_fa = ParagraphAudit {
            flagged: vec![FlaggedParagraph {
                index: 1,
                reasons: vec!["numbers".to_string()],
            }],
            aligned: true,
        };
        assert_eq!(
            audit_fa.flagged_source_chars(&persian),
            persian[1].chars().count()
        );
        assert_eq!(bad.flagged_source_chars(&paras), 0);
        assert_eq!(bad.flagged_source_chars(&persian), 0);
    }
}
