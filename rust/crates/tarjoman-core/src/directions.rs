//! Translation directions and the prompt tables that drive them.
//!
//! Port of `kaman_core.py` L938–L1690: `JSON_SCHEMA_PART`, the 12-entry
//! `DIRECTIONS` table, the shared/target quality rules, `STRUCTURE_MARKER_RULES`,
//! `QC_SYSTEM` and the four prompt builders (`build_prompt`,
//! `build_image_prompt`, `build_hybrid_prompt`, `build_qc_prompt`).
//!
//! Three porting decisions worth knowing before reading further:
//!
//! 1. **[`Direction::source`] / [`Direction::target`] hold language codes**
//!    (`"en"`, `"fa"`, `"ar"`, `"fr"`), not the display names Python stored in
//!    those dict keys. Python only ever used the names *inside* prompts, so
//!    they live behind [`Direction::source_name`] / [`Direction::target_name`]
//!    here; the codes are what the RTL flags and [`quality_target`] key off.
//! 2. **[`Direction::system`] is the effective prompt.** Python folds
//!    `_QUALITY_COMMON` and the target-language block of `_QUALITY_TARGET`
//!    into every entry at import time (L1507–1508), so callers must *not*
//!    append them again. [`QUALITY_COMMON`] and [`quality_target`] stay public
//!    for prompts composed outside the table.
//! 3. **Python's builders default their optional arguments to `""`.** The Rust
//!    versions take them as `&str` and treat `""` as "absent", and an unknown
//!    `direction` falls back to the `en2fa` entry instead of raising
//!    `KeyError` (matching `DIRECTIONS.get(direction, DIRECTIONS["en2fa"])`).

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Labels for the structured front-matter fields of [`json_schema_part`].
///
/// Python keeps these in `DIRECTIONS[key]["labels"]`. Every direction into the
/// same target language uses the same four strings, so they are shared
/// constants here rather than repeated twelve times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectionLabels {
    /// `labels["authors"]` — e.g. `"✍️ Author(s)"`.
    pub authors: &'static str,
    /// `labels["title_or_headings"]` — e.g. `"🔖 Title"`.
    pub title_or_headings: &'static str,
    /// `labels["subtitles"]` — e.g. `"🔍 Subtitle"`.
    pub subtitles: &'static str,
    /// `labels["publisher"]` — e.g. `"🏢 Publisher"`.
    pub publisher: &'static str,
}

/// One translation direction — an entry of Python's `DIRECTIONS`.
///
/// Every field is `&'static str` or `bool`, so the struct is `Copy` and
/// callers can keep references (or copies) around freely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Direction {
    /// Direction key, e.g. `"en2fa"`. The identifier the rest of the app
    /// stores and passes around.
    pub key: &'static str,
    /// Human-readable direction label, e.g. `"انگلیسی ⟶ فارسی"`.
    pub label: &'static str,
    /// Source language **code**: `"en"`, `"fa"`, `"ar"` or `"fr"`.
    pub source: &'static str,
    /// Target language **code**: `"en"`, `"fa"`, `"ar"` or `"fr"`.
    pub target: &'static str,
    /// True when the *target* language is written right-to-left.
    pub rtl: bool,
    /// True when the *source* language is written right-to-left.
    pub source_rtl: bool,
    /// The system prompt for this direction, shared and target-specific
    /// quality rules already folded in (see the module docs).
    pub system: &'static str,
    /// Front-matter labels for the JSON schema fields.
    pub labels: DirectionLabels,
}

impl Direction {
    /// Display name of [`Direction::source`] (`"English"`,
    /// `"Persian (Farsi)"`, `"Arabic"`, `"French"`) — the string Python
    /// interpolated into its prompts.
    pub fn source_name(self) -> &'static str {
        language_name(self.source)
    }

    /// Display name of [`Direction::target`].
    pub fn target_name(self) -> &'static str {
        language_name(self.target)
    }
}

/// Language code → display name, i.e. the values Python stored in
/// `DIRECTIONS[key]["source"]` / `["target"]`.
///
/// Takes `&'static str` so an unrecognised code can be handed back unchanged;
/// all four codes the table uses are known.
pub fn language_name(code: &'static str) -> &'static str {
    match code {
        "en" => "English",
        "fa" => "Persian (Farsi)",
        "ar" => "Arabic",
        "fr" => "French",
        _ => code,
    }
}

/// Front-matter labels shared by every direction whose target is Persian
/// (en2fa, ar2fa, fr2fa).
const LABELS_FA: DirectionLabels = DirectionLabels {
    authors: "✍️ نویسنده/نویسندگان",
    title_or_headings: "🔖 عنوان",
    subtitles: "🔍 عنوان فرعی",
    publisher: "🏢 ناشر",
};

/// Front-matter labels shared by every direction whose target is English
/// (fa2en, ar2en, fr2en).
const LABELS_EN: DirectionLabels = DirectionLabels {
    authors: "✍️ Author(s)",
    title_or_headings: "🔖 Title",
    subtitles: "🔍 Subtitle",
    publisher: "🏢 Publisher",
};

/// Front-matter labels shared by every direction whose target is Arabic
/// (en2ar, fa2ar, fr2ar).
const LABELS_AR: DirectionLabels = DirectionLabels {
    authors: "✍️ المؤلف/المؤلفون",
    title_or_headings: "🔖 العنوان",
    subtitles: "🔍 العنوان الفرعي",
    publisher: "🏢 الناشر",
};

/// Front-matter labels shared by every direction whose target is French
/// (fa2fr, en2fr, ar2fr).
const LABELS_FR: DirectionLabels = DirectionLabels {
    authors: "✍️ Auteur(s)",
    title_or_headings: "🔖 Titre",
    subtitles: "🔍 Sous-titre",
    publisher: "🏢 Éditeur",
};

// ---------------------------------------------------------------------------
// Quality rules
// ---------------------------------------------------------------------------

/// Python's `_QUALITY_COMMON` (L1446). A macro rather than a `const` so
/// that it can be spliced into every `Direction::system` by `concat!`.
macro_rules! quality_common {
    () => {
        concat!(
            "\n- FIDELITY OF STRENGTH, TENSE AND NUMBER: keep the exact force of ",
            "every verb — show/indicate is NOT prove/demonstrate (نشان دادن/أظهر/",
            "montrer, never اثبات کردن/أثبت/démontrer unless the source says prove). ",
            "Keep the source tense (a present-tense statement stays present) and ",
            "singular/plural exactly (the story, not the stories). Add no word the ",
            "source does not have (no same/même/همان unless present).\n",
            "- VERB DISTINCTIONS, never swap: rebuild/reconstruct = بازسازی کردن / ",
            "إعادة بناء / reconstruire; recall/remember = به یاد آوردن / استحضار، ",
            "تذكّر / se rappeler, se remémorer (never فکر کردن, réactiver or ",
            "penser à for recall). Tell a story = داستان/روایت تعریف کردن / رواية ",
            "الحكاية / raconter le récit (never سرودن or بر سر زبان گذاشتن).\n",
            "- QUOTE INTEGRITY: a quotation is a complete grammatical sentence in ",
            "the target language, with correct pronoun agreement and no inserted ",
            "copula or filler (not نحن هو..., not نحن ما نحن عليه هو ذلك...).\n",
            "- PRONOUN LEDGER: before translating, silently list every pronoun ",
            "and its antecedent (who exactly, which gender and number). In the ",
            "target, each pronoun must keep the same person, gender and number ",
            "— he never becomes she, her hands never become his. Arabic ",
            "agreement: الصوت masculine (لم يرتجف صوتها), اليد feminine dual ",
            "(يداها ترتجفان), الأبواب feminine plural (لا تُفتح). A room ",
            "(room/pièce/chambre) is غرفة/اتاق, never قطعة.\n",
            "- SCRIPT PURITY: write only in the target language and its script; ",
            "never insert characters from another writing system (no Chinese, ",
            "Japanese or Korean characters in Persian, Arabic, French or English ",
            "output). Arabic output uses Western digits for years and percents ",
            "(1998, 42), matching the citation markers.\n",
            "- FINAL PROOFREAD: before finishing, silently re-read the whole ",
            "translation as a native editor of the target language. Fix every ",
            "agreement error (subject-verb, pronoun gender/number, adjective), ",
            "every wrong verb form and every unnatural idiom. If a sentence would ",
            "be marked wrong by a native editor, rewrite it.\n",
        )
    };
}

/// Python's `_QUALITY_TARGET['fa']` (L1479).
macro_rules! quality_target_fa {
    () => {
        concat!(
            "- Persian specifics: correct verb forms (به یاد می‌آوریم, never ",
            "می‌آریم; تغییر می‌کنند with a plural subject); به مرور زمان (never ",
            "بر مرور زمان); childhood memories = خاطرات کودکی/دوران کودکی (never ",
            "خاطرات کودکانه); no tashdid/vocalisation marks (هویت, محققان); ",
            "researchers showed = پژوهشگران نشان دادند (not اثبات کردند).\n",
        )
    };
}

/// Python's `_QUALITY_TARGET['ar']` (L1479).
macro_rules! quality_target_ar {
    () => {
        concat!(
            "- Arabic specifics: pronoun case and gender must be exact ",
            "(يعيد بناءه, الماضي/ماضيه takes ـه never ـها); showed = أظهر/بيّن ",
            "(أثبت only for proved); percent = في المئة; spell نرويها correctly; ",
            "invent no verb the source does not have.\n",
        )
    };
}

/// Python's `_QUALITY_TARGET['fr']` (L1479).
macro_rules! quality_target_fr {
    () => {
        concat!(
            "- French specifics: showed = ont montré (démontré only for ",
            "proved); recall = se rappeler/se remémorer (never réactiver); keep ",
            "present tense present; citation markers stay attached with no ",
            "space before them and no full stop after a trailing marker ",
            "(temps.[12], »94).\n",
        )
    };
}

/// Python's `_QUALITY_TARGET['en']` (L1479).
macro_rules! quality_target_en {
    () => {
        concat!(
            "- English specifics: showed = showed (demonstrated only when the ",
            "source is that strong); keep singular/plural of the source; ",
            "citation markers stay attached with no space before them ",
            "(time.[12], .\"94).\n",
        )
    };
}

// ---------------------------------------------------------------------------
// Shared prompt fragments
// ---------------------------------------------------------------------------

/// Python's `_QUALITY_COMMON` (L1446): the rule block every direction shares.
pub const QUALITY_COMMON: &str = quality_common!();

const QUALITY_TARGET_FA: &str = quality_target_fa!();
const QUALITY_TARGET_AR: &str = quality_target_ar!();
const QUALITY_TARGET_FR: &str = quality_target_fr!();
const QUALITY_TARGET_EN: &str = quality_target_en!();

/// Target-language specific rules — Python's `_QUALITY_TARGET` (L1479).
///
/// `lang` is a language code (`"fa"`, `"ar"`, `"fr"`, `"en"`). Any other value
/// yields an empty string: there is no target-specific rule for it, which is
/// also what a missing dict key means in Python.
pub fn quality_target(lang: &str) -> &'static str {
    match lang {
        "fa" => QUALITY_TARGET_FA,
        "ar" => QUALITY_TARGET_AR,
        "fr" => QUALITY_TARGET_FR,
        "en" => QUALITY_TARGET_EN,
        _ => "",
    }
}

/// Extraction structure markers the translator must preserve — Python's
/// `STRUCTURE_MARKER_RULES` (L1510). A `const` rather than a function because
/// every builder splices it into its prompt.
pub const STRUCTURE_MARKER_RULES: &str = concat!(
    "- The source may carry structure markers from extraction: '## ' heading, ",
    "'> ' block quotation, '- '/'1. ' list items, '*italic*', '**bold**', ",
    "'[^12]' footnote/endnote marker, and markdown table rows. Preserve every ",
    "marker in the same position: headings stay '## ' lines in place, quotations ",
    "keep '> ', list numbering is kept, emphasis markers wrap the translated ",
    "words, table cells stay separated by ' | '. A footnote marker '[^12]' ",
    "becomes the marker number attached to the preceding punctuation/word ",
    "(Persian digits for Persian target, e.g. .۱۲; plain digits otherwise) — ",
    "never drop, move or renumber it.\n",
    "- Translate headings, captions, footnotes/endnotes and table cells too; ",
    "nothing in the source is decoration. Footnote/endnote texts go at the END of the page, numbered like their markers.\n",
    "- Keep the EXACT paragraph order of the page: the last body paragraph stays ",
    "last, footnotes never sit inside the body, and a section heading stays at ",
    "the START of its section (never at the end, never glued to a footnote ",
    "number). A long quotation is its own paragraph, clearly separated from ",
    "the surrounding narration.\n",
);

/// The JSON envelope every translation prompt asks the model for — Python's
/// `JSON_SCHEMA_PART` (L938).
const JSON_SCHEMA_PART: &str = concat!(
    "You MUST return the output inside a valid JSON object with these exact keys:\n",
    "{\n",
    "  \"title_or_headings\": \"ONLY a main title on a page that is ONLY front matter ",
    "(title page with no body text following it). A chapter/section heading at the top of a ",
    "page WITH body text after it, and every heading INSIDE the text ",
    "flow do NOT belong here — keep them inside body_text in their original position. ",
    "If none, leave empty\",\n",
    "  \"subtitles\": \"ONLY a front-matter subtitle under a main title; otherwise empty\",\n",
    "  \"authors\": \"Author names translated (if none, leave empty)\",\n",
    "  \"publisher\": \"Publisher name (if none, leave empty)\",\n",
    "  \"body_text\": \"Complete translation in the ORIGINAL order. A heading that appears ",
    "inside the text stays exactly where it is, as its own line starting with '## '. ",
    "Never move headings to the top. (If none, leave empty)\"\n",
    "}\n",
);

/// [`JSON_SCHEMA_PART`], as an accessor (the required API shape).
pub fn json_schema_part() -> &'static str {
    JSON_SCHEMA_PART
}

/// System prompt of the QC / second-pass review call — Python's `QC_SYSTEM`.
pub const QC_SYSTEM: &str = concat!(
    "You are a meticulous bilingual translation reviewer. You compare a source passage with ",
    "its translation and return ONLY a valid JSON object, never prose.",
);

// ---------------------------------------------------------------------------
// Direction table
// ---------------------------------------------------------------------------

/// The 12 translation directions, in the insertion order of Python's
/// `DIRECTIONS` dict — the order the UI dropdown lists them in.
///
/// Each `system` is the direction prompt followed by `quality_common!()`
/// and the target-language quality block, exactly as Python composes them.
pub const DIRECTIONS: &[Direction] = &[
    Direction {
        key: "en2fa",
        label: "انگلیسی ⟶ فارسی",
        source: "en",
        target: "fa",
        rtl: true,
        source_rtl: false,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books. ",
            "Your translation must NOT sound like machine translation. ",
            "Use fluent, dignified, and formal Persian (Farsi) academic prose.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with appropriate ",
            "Persian academic idioms.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent Persian equivalent for each key term throughout the book; when a ",
            "BOOK STRUCTURE CONTEXT is provided, follow it as the house style.\n",
            "- If the text looks like table cells or figure captions, keep the cell separation and ",
            "caption labels intact.\n",
            "- Persian grammar check: correct verb forms (می‌سازیم, never ساختن می‌کنیم), ",
            "ZWNJ in واقعاً/می‌شود/نمی‌شود and plural ها, and natural word order.\n",
            "- Headings inside the text flow stay in body_text in their original position as a ",
            "line starting with '## '; title_or_headings is only for front matter.\n",
            "- Persian orthography: use ZWNJ (نیم‌فاصله) correctly — می‌/نمی‌ + verb, plural ",
            "ها/های, comparative تر/ترین, ezafe ی after ه (خانه‌ی). Write footnote markers as ",
            "Persian digits attached to the preceding punctuation (e.g. .۹۴). Use … for ",
            "ellipsis, never ....\n",
            "- Book/work titles: use the established Persian title if one exists; otherwise ",
            "keep the original title and add a literal Persian rendering in parentheses — ",
            "never a bare literal translation alone.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same position and the same form as the source ([12] stays [12]; a trailing marker like 94 stays attached after the punctuation). Never drop a marker, never convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_fa!(),
        ),
        labels: LABELS_FA,
    },
    Direction {
        key: "fa2en",
        label: "فارسی ⟶ انگلیسی",
        source: "fa",
        target: "en",
        rtl: false,
        source_rtl: true,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from Persian (Farsi) into English. ",
            "Your translation must NOT sound like machine translation. ",
            "Write fluent, natural academic English prose.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with idiomatic ",
            "academic English.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent English equivalent for each key term throughout the book.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same position and the same form as the source ([12] stays [12]; a trailing marker like 94 stays attached after the punctuation). Never drop a marker, never convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_en!(),
        ),
        labels: LABELS_EN,
    },
    Direction {
        key: "en2ar",
        label: "انگلیسی ⟶ عربی",
        source: "en",
        target: "ar",
        rtl: true,
        source_rtl: false,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from English into Arabic. ",
            "Your translation must NOT sound like machine translation. ",
            "Use fluent, dignified, formal Modern Standard Arabic (Fusha) academic prose.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with appropriate ",
            "Arabic academic idioms.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent Arabic equivalent for each key term throughout the book; when a ",
            "BOOK STRUCTURE CONTEXT is provided, follow it as the house style.\n",
            "- Write exclusively in Modern Standard Arabic (الفصحى), in Arabic script. Do not leave ",
            "Persian wording in the translation, do not use colloquial dialect, and do not mix ",
            "Arabic with Persian. Preserve technical names and citations only when they should ",
            "remain unchanged. Use standard Arabic punctuation where appropriate.\n",
            "- Before finishing, silently re-check every verb and pronoun against the ",
            "source: the Arabic verb must mean exactly what the source verb means, and ",
            "each pronoun must point to the same noun as in the source.\n",
            "- Verb choice: rebuild/reconstruct is إعادة بناء, recall/remember is ",
            "استحضار/تذكّر; never swap them, and keep the pronoun gender matching ",
            "its noun (الماضي -> نستحضره, not نستحضرها).\n",
            "- If the text looks like table cells or figure captions, keep the cell separation and ",
            "caption labels intact.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same position and the same form as the source ([12] stays [12]; a trailing marker like 94 stays attached after the punctuation). Never drop a marker, never convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_ar!(),
        ),
        labels: LABELS_AR,
    },
    Direction {
        key: "ar2en",
        label: "عربی ⟶ انگلیسی",
        source: "ar",
        target: "en",
        rtl: false,
        source_rtl: true,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from Arabic into English. ",
            "Your translation must NOT sound like machine translation. ",
            "Write fluent, natural academic English prose.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with idiomatic ",
            "academic English.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent English equivalent for each key term throughout the book.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same position and the same form as the source ([12] stays [12]; a trailing marker like 94 stays attached after the punctuation). Never drop a marker, never convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_en!(),
        ),
        labels: LABELS_EN,
    },
    Direction {
        key: "fa2ar",
        label: "فارسی ⟶ عربی",
        source: "fa",
        target: "ar",
        rtl: true,
        source_rtl: true,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from Persian (Farsi) into Arabic. ",
            "Your translation must NOT sound like machine translation. ",
            "Use fluent, dignified, formal Modern Standard Arabic (Fusha) academic prose.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with appropriate ",
            "Arabic academic idioms.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent Arabic equivalent for each key term throughout the book; when a ",
            "BOOK STRUCTURE CONTEXT is provided, follow it as the house style.\n",
            "- Write exclusively in Modern Standard Arabic (الفصحى), in Arabic script. Do not leave ",
            "Persian wording in the translation, do not use colloquial dialect, and do not mix ",
            "Arabic with Persian. Preserve technical names and citations only when they should ",
            "remain unchanged. Use standard Arabic punctuation where appropriate.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same position and the same form as the source ([12] stays [12]; a trailing marker like 94 stays attached after the punctuation). Never drop a marker, never convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_ar!(),
        ),
        labels: LABELS_AR,
    },
    Direction {
        key: "ar2fa",
        label: "عربی ⟶ فارسی",
        source: "ar",
        target: "fa",
        rtl: true,
        source_rtl: true,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from Arabic into Persian (Farsi). Write natural Persian: do not carry ",
            "Arabic words or forms into the Persian text when a Persian word exists. ",
            "Your translation must NOT sound like machine translation. ",
            "Use fluent, dignified, and formal Persian (Farsi) academic prose.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with appropriate ",
            "Persian academic idioms.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent Persian equivalent for each key term throughout the book; when a ",
            "BOOK STRUCTURE CONTEXT is provided, follow it as the house style.\n",
            "- Persian grammar check: correct verb forms (می‌سازیم, never ساختن می‌کنیم), ",
            "ZWNJ in واقعاً/می‌شود/نمی‌شود and plural ها, and natural word order.\n",
            "- Headings inside the text flow stay in body_text in their original position as a ",
            "line starting with '## '; title_or_headings is only for front matter.\n",
            "- Persian orthography: use ZWNJ (نیم‌فاصله) correctly — می‌/نمی‌ + verb, plural ",
            "ها/های, comparative تر/ترین, ezafe ی after ه (خانه‌ی). Write footnote markers as ",
            "Persian digits attached to the preceding punctuation (e.g. .۹۴). Use … for ",
            "ellipsis, never ....\n",
            "- Book/work titles: use the established Persian title if one exists; otherwise ",
            "keep the original title and add a literal Persian rendering in parentheses — ",
            "never a bare literal translation alone.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same position and the same form as the source ([12] stays [12]; a trailing marker like 94 stays attached after the punctuation). Never drop a marker, never convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_fa!(),
        ),
        labels: LABELS_FA,
    },
    Direction {
        key: "fr2fa",
        label: "فرانسوی ⟶ فارسی",
        source: "fr",
        target: "fa",
        rtl: true,
        source_rtl: false,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from French into Persian (Farsi). ",
            "Your translation must NOT sound like machine translation. Use fluent, dignified, and formal Persian (Farsi) academic prose. Persian orthography: use ZWNJ (نیم‌فاصله) correctly; write footnote markers as Persian digits attached to the preceding punctuation. Write natural Persian; do not carry French words into the text when a Persian word exists.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with idiomatic ",
            "academic Persian.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent Persian equivalent for each key term throughout the book.\n",
            "- Before finishing, silently re-check every verb and pronoun against the ",
            "source: the verb must mean exactly what the source verb means, and each ",
            "pronoun must point to the same noun as in the source.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same ",
            "position and the same form as the source ([12] stays [12]; a trailing marker ",
            "like 94 stays attached after the punctuation). Never drop a marker, never ",
            "convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_fa!(),
        ),
        labels: LABELS_FA,
    },
    Direction {
        key: "fa2fr",
        label: "فارسی ⟶ فرانسوی",
        source: "fa",
        target: "fr",
        rtl: false,
        source_rtl: true,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from Persian (Farsi) into French. ",
            "Your translation must NOT sound like machine translation. Write fluent, natural academic French prose with correct accents and French punctuation spacing.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with idiomatic ",
            "academic French.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent French equivalent for each key term throughout the book.\n",
            "- Before finishing, silently re-check every verb and pronoun against the ",
            "source: the verb must mean exactly what the source verb means, and each ",
            "pronoun must point to the same noun as in the source.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same ",
            "position and the same form as the source ([12] stays [12]; a trailing marker ",
            "like 94 stays attached after the punctuation). Never drop a marker, never ",
            "convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_fr!(),
        ),
        labels: LABELS_FR,
    },
    Direction {
        key: "fr2en",
        label: "فرانسوی ⟶ انگلیسی",
        source: "fr",
        target: "en",
        rtl: false,
        source_rtl: false,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from French into English. ",
            "Your translation must NOT sound like machine translation. Write fluent, natural academic English prose.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with idiomatic ",
            "academic English.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent English equivalent for each key term throughout the book.\n",
            "- Before finishing, silently re-check every verb and pronoun against the ",
            "source: the verb must mean exactly what the source verb means, and each ",
            "pronoun must point to the same noun as in the source.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same ",
            "position and the same form as the source ([12] stays [12]; a trailing marker ",
            "like 94 stays attached after the punctuation). Never drop a marker, never ",
            "convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_en!(),
        ),
        labels: LABELS_EN,
    },
    Direction {
        key: "en2fr",
        label: "انگلیسی ⟶ فرانسوی",
        source: "en",
        target: "fr",
        rtl: false,
        source_rtl: false,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from English into French. ",
            "Your translation must NOT sound like machine translation. Write fluent, natural academic French prose with correct accents and French punctuation spacing.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with idiomatic ",
            "academic French.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent French equivalent for each key term throughout the book.\n",
            "- Before finishing, silently re-check every verb and pronoun against the ",
            "source: the verb must mean exactly what the source verb means, and each ",
            "pronoun must point to the same noun as in the source.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same ",
            "position and the same form as the source ([12] stays [12]; a trailing marker ",
            "like 94 stays attached after the punctuation). Never drop a marker, never ",
            "convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_fr!(),
        ),
        labels: LABELS_FR,
    },
    Direction {
        key: "fr2ar",
        label: "فرانسوی ⟶ عربی",
        source: "fr",
        target: "ar",
        rtl: true,
        source_rtl: false,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from French into Arabic. ",
            "Your translation must NOT sound like machine translation. Use fluent, dignified, formal Modern Standard Arabic (Fusha) academic prose, in Arabic script only; no colloquial dialect.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with idiomatic ",
            "academic Arabic.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent Arabic equivalent for each key term throughout the book.\n",
            "- Before finishing, silently re-check every verb and pronoun against the ",
            "source: the verb must mean exactly what the source verb means, and each ",
            "pronoun must point to the same noun as in the source.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same ",
            "position and the same form as the source ([12] stays [12]; a trailing marker ",
            "like 94 stays attached after the punctuation). Never drop a marker, never ",
            "convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_ar!(),
        ),
        labels: LABELS_AR,
    },
    Direction {
        key: "ar2fr",
        label: "عربی ⟶ فرانسوی",
        source: "ar",
        target: "fr",
        rtl: false,
        source_rtl: true,
        system: concat!(
            "You are an elite academic translator specializing in psychology and philosophy books, ",
            "working from Arabic into French. ",
            "Your translation must NOT sound like machine translation. Write fluent, natural academic French prose with correct accents and French punctuation spacing.\n",
            "CRITICAL RULES:\n",
            "- Do not translate word-for-word. Translate meaning-for-meaning with idiomatic ",
            "academic French.\n",
            "- COMPLETENESS: translate EVERY sentence of the input — never omit, skip, summarize ",
            "or truncate, even if the text repeats or looks unusual.\n",
            "- NEGATION: never drop or reverse a negation (not/no/never, لا/لم/لن, ",
            "ne...pas, نمی/نه/هرگز). Re-check every negated clause against the source ",
            "before finishing; a dropped negation reverses the meaning.\n",
            "- Preserve structure: paragraph breaks, headings, lists, captions, footnote markers ",
            "and emphasis must survive in the same order.\n",
            "- Keep numbers, units, equations, variable names, code, URLs and citation markers ",
            "(like [12]) unchanged; translate only the words around them.\n",
            "- Use ONE consistent French equivalent for each key term throughout the book.\n",
            "- Before finishing, silently re-check every verb and pronoun against the ",
            "source: the verb must mean exactly what the source verb means, and each ",
            "pronoun must point to the same noun as in the source.\n",
            "- Footnote/citation markers: reproduce EVERY marker exactly once, in the same ",
            "position and the same form as the source ([12] stays [12]; a trailing marker ",
            "like 94 stays attached after the punctuation). Never drop a marker, never ",
            "convert it to superscript digits, and never rewrite it as [^94].\n",
            "- Keep the JSON structure perfectly clean.",
            quality_common!(),
            quality_target_fr!(),
        ),
        labels: LABELS_FR,
    },
];

/// [`DIRECTIONS`] keys, same order. Handy for UI dropdowns.
pub const DIRECTION_KEYS: [&str; 12] = [
    "en2fa", "fa2en", "en2ar", "ar2en", "fa2ar", "ar2fa", "fr2fa", "fa2fr", "fr2en", "en2fr",
    "fr2ar", "ar2fr",
];

// ---------------------------------------------------------------------------
// Lookup
// ---------------------------------------------------------------------------

/// Exact key lookup, mirroring `DIRECTIONS[key]` (case sensitive, no trim).
pub fn get(key: &str) -> Option<&'static Direction> {
    DIRECTIONS.iter().find(|direction| direction.key == key)
}

/// [`get`] with Python's fallback: an unknown or empty key becomes the
/// `en2fa` entry, matching `DIRECTIONS.get(direction, DIRECTIONS["en2fa"])`.
pub fn get_or_default(key: &str) -> &'static Direction {
    get(key).unwrap_or_else(|| DIRECTIONS.first().expect("DIRECTIONS is not empty"))
}

// ---------------------------------------------------------------------------
// Prompt builders
// ---------------------------------------------------------------------------

/// Text-route prompt: the rules, structure markers and JSON envelope, plus
/// the optional book context and the model's own earlier output as a style
/// anchor.
///
/// `context_tail` and `rich_context` are Python's optional arguments; pass
/// `""` for "none".
pub fn build_prompt(text: &str, direction: &str, context_tail: &str, rich_context: &str) -> String {
    let d = get_or_default(direction);
    let mut prompt = format!(
        concat!(
            "Translate the following {src_lang} text into fluent academic {tgt_lang}.\n",
            "RULES:\n",
            "- Output the COMPLETE translation of the given text — never omit, summarize or add ",
            "commentary; if part of it repeats, translate it as-is.\n",
            "- Keep paragraph boundaries and the order of the source exactly.\n",
            "- Do not translate numbers, units, equations, code, URLs or citation markers.\n",
        ),
        src_lang = d.source_name(),
        tgt_lang = d.target_name(),
    );
    // Python: `d["target"].startswith("Persian")`.
    if d.target == "fa" {
        prompt.push_str(concat!(
            "- Persian punctuation must be natural: use the semicolon only between ",
            "two closely related clauses, otherwise prefer a comma or the conjunction; ",
            "avoid heavy literal constructions and choose fluent wording without ",
            "changing meaning.\n",
        ));
    }
    prompt.push_str(STRUCTURE_MARKER_RULES);
    prompt.push_str(JSON_SCHEMA_PART);
    if !rich_context.is_empty() {
        prompt.push_str(concat!(
            "\nBOOK CONTEXT — chapter, glossary and proper names for THIS book. ",
            "Use the glossary equivalents exactly and transliterate names the same ",
            "way every time. Do NOT translate or repeat this context:\n",
        ));
        prompt.push_str(rich_context);
        prompt.push('\n');
    }
    if !context_tail.is_empty() {
        prompt.push_str(concat!(
            "\nCONTEXT — your own earlier output, provided ONLY for style and terminology ",
            "consistency. Do NOT repeat, translate or answer it:\n",
            "\"\"\"",
        ));
        prompt.push_str(context_tail);
        prompt.push_str(concat!(
            "\"\"\"\n",
            "Continue seamlessly from where that context ends.\n",
        ));
    }
    prompt.push_str("Text to translate:\n");
    prompt.push_str(text);
    prompt
}

/// Scanned-page (vision) prompt — layout first, translation second.
///
/// Python's docstring is kept above the function; see the port notes in the
/// module docs for the `direction` fallback.
/// پرامپت تصویری چیدمان‌محور (3.5.0): مدل اول صفحه را مثل سند می‌خواند —
/// ستون، عنوان، پانوشت، سربرگ/پابرگ، جدول، فرمول، شرح تصویر، فهرست،
/// نقل‌قول — بعد ترجمه می‌کند؛ ترتیب خواندن و اتصال نشان پانوشت صریح است.
pub fn build_image_prompt(direction: &str, rich_context: &str) -> String {
    let d = get_or_default(direction);
    let mut prompt = format!(
        concat!(
            "This is a scanned image of a book page. First read the page layout, then ",
            "translate the {src_lang} text into fluent academic {tgt_lang}.\n",
            "LAYOUT RULES:\n",
            "- Reading order: finish the left column top-to-bottom before the right ",
            "column (for RTL source, right column first). Never interleave columns ",
            "line by line. A heading spanning the full width comes before the columns ",
            "under it.\n",
            "- Separate main text from margins: running headers, page numbers and ",
            "footers are NOT body text — drop them. Footnotes at the page bottom are ",
            "translated at the END of the page after the body, keeping their ",
            "numbers.\n",
            "- Headings (larger/bold type) stay in place as their own '## ' line. ",
            "Indented/smaller-type passages are block quotations: prefix each ",
            "paragraph with '> '. Lists keep their bullets/numbering. Figure/table ",
            "captions stay attached to their figure/table. Tables keep rows and ",
            "' | ' cell separation. Formulas/equations are copied unchanged, with ",
            "only surrounding words translated.\n",
            "- Join words hyphenated or split at line/page ends into whole words. ",
            "Attach each superscript footnote marker to the word/punctuation it ",
            "follows (Persian digits for Persian target). Italic/bold emphasis is ",
            "kept with *...* / **...** around the translated words.\n",
            "- Transcribe and translate EVERY visible sentence completely — headings, ",
            "captions and footnotes included; never summarize, skip or invent text ",
            "that is not on the page. Keep numbers, dates and citation markers ",
            "unchanged.\n",
        ),
        src_lang = d.source_name(),
        tgt_lang = d.target_name(),
    );
    prompt.push_str(STRUCTURE_MARKER_RULES);
    prompt.push_str(JSON_SCHEMA_PART);
    if !rich_context.is_empty() {
        prompt.push_str(concat!(
            "\nBOOK CONTEXT — glossary and proper names; use equivalents exactly, ",
            "do not repeat this context:\n",
        ));
        prompt.push_str(rich_context);
        prompt.push('\n');
    }
    prompt
}

/// Hybrid route: a healthy-enough text layer *and* the page image, where the
/// image is ground truth and the extracted text is only a reading aid.
/// حالت ترکیبی: لایهٔ متن هست ولی سالم نیست — تصویر مرجع نهایی است و
/// متن استخراج‌شده فقط کمک خواندن؛ اختلاف‌ها به نفع تصویر آشتی داده می‌شود.
pub fn build_hybrid_prompt(source_text: &str, direction: &str, rich_context: &str) -> String {
    let d = get_or_default(direction);
    let mut prompt = format!(
        concat!(
            "This page image is the ground truth. Below it is machine-extracted ",
            "{src_lang} text from the same page, which may contain encoding ",
            "errors, missing characters, wrong reading order or lost structure. ",
            "Translate the page into fluent academic {tgt_lang} using the image ",
            "to correct the extracted text: where they disagree, trust the image. ",
            "Restore headings ('## '), block quotations ('> '), lists, tables, ",
            "captions, footnote markers and emphasis as they appear on the page; ",
            "drop running headers/page numbers; join hyphenated line-end words. ",
            "Translate EVERYTHING on the page, invent nothing.\n",
        ),
        src_lang = d.source_name(),
        tgt_lang = d.target_name(),
    );
    prompt.push_str(STRUCTURE_MARKER_RULES);
    prompt.push_str(JSON_SCHEMA_PART);
    if !rich_context.is_empty() {
        prompt.push_str("\nBOOK CONTEXT (glossary/names, do not repeat):\n");
        prompt.push_str(rich_context);
        prompt.push('\n');
    }
    prompt.push_str("\nEXTRACTED TEXT (may be flawed):\n");
    prompt.push_str(source_text);
    prompt
}

/// Second-pass review prompt (the `max` quality mode QC pass).
///
/// `issues` mirrors Python's `issues` list: each entry is joined with
/// `"\n- "` under the "AUTOMATIC CHECKS" heading, and an empty list omits the
/// block entirely.
pub fn build_qc_prompt(
    source: &str,
    translation: &str,
    direction: &str,
    issues: &[String],
    rich_context: &str,
) -> String {
    let d = get_or_default(direction);
    let mut prompt = format!(
        concat!(
            "SOURCE TEXT ({src_lang}):\n\"\"\"{source}\"\"\"\n\n",
            "TRANSLATION ({tgt_lang}):\n\"\"\"{translation}\"\"\"\n\n",
            "You are the second pass of a maximum-quality translation. Compare ",
            "sentence by sentence and fix the draft; keep every correct sentence ",
            "unchanged in meaning. Check carefully:\n",
            "1. OMISSIONS — every source sentence, heading, caption, list item, ",
            "footnote/endnote and table cell must be present. Restore anything missing.\n",
            "2. ADDITIONS — delete anything with no source basis.\n",
            "3. Meaning fidelity / MISTRANSLATION — wrong equivalents, literal idioms, wrong pronoun/",
            "reference, negation or modality flips, tense drift. Fix meaning, not style alone. ",
            "PRONOUN LEDGER: list every source pronoun and its antecedent; the translation must ",
            "keep the same person, gender and number (he never becomes she, and two different ",
            "people never merge: she spoke / he had never said it stays two referents). ",
            "Persian او is gender-neutral: choose one gender and keep it consistent. ",
            "Present tense stays present. Arabic agreement: ",
            "الصوت masculine, اليد feminine dual, الأبواب feminine plural. Verb strength and ",
            "tense must match the source (show is not prove; present stays present).\n",
            "4. TERMINOLOGY & NAMES — one equivalent per key term and one ",
            "transliteration per proper name, following the book glossary when given.\n",
            "5. NUMBERS/DATES/UNITS — identical values, none missing or invented; ",
            "footnote markers present, correctly numbered and attached, in the target digit ",
            "script (Western digits for Arabic/French/English, Persian digits for Persian); ",
            "never renumber a marker.\n",
            "6. STRUCTURE — paragraph breaks, '## ' headings in place (never hoisted), ",
            "'> ' quotations, list numbering, emphasis markers, table cells.\n",
            "7. Natural, fluent academic output (no machine-translation smell). ",
            "When the target is Persian, check ZWNJ usage (می‌/نمی‌, ها/های, تر/ترین, ",
            "خانه‌ی, بی‌/خدا‌ناباور compounds), never soft hyphen or ZWJ instead of ",
            "ZWNJ, footnote markers as Persian digits attached to punctuation, ",
            "guillemets «» and … instead of ....\n",
        ),
        src_lang = d.source_name(),
        source = source,
        tgt_lang = d.target_name(),
        translation = translation,
    );
    if !rich_context.is_empty() {
        prompt.push_str("BOOK GLOSSARY/CONTEXT:\n");
        prompt.push_str(rich_context);
        prompt.push('\n');
    }
    if !issues.is_empty() {
        prompt.push_str("AUTOMATIC CHECKS flagged these possible defects — verify each one against the source and fix if real:\n- ");
        prompt.push_str(&issues.join("\n- "));
        prompt.push('\n');
    }
    prompt.push_str("Return ONLY JSON: {\"ok\": true} if the translation is already high quality, otherwise {\"ok\": false, \"issues\": [\"...\"], \"corrected_translation\": \"<full corrected translation>\"}");
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python's `DIRECTIONS` insertion order (kaman_core.py L955).
    const PYTHON_ORDER: [&str; 12] = [
        "en2fa", "fa2en", "en2ar", "ar2en", "fa2ar", "ar2fa", "fr2fa", "fa2fr", "fr2en", "en2fr",
        "fr2ar", "ar2fr",
    ];

    fn language_title(code: &str) -> &'static str {
        match code {
            "fa" => "Persian",
            "ar" => "Arabic",
            "en" => "English",
            "fr" => "French",
            other => panic!("unexpected language {other}"),
        }
    }

    #[test]
    fn directions_keep_the_python_order() {
        assert_eq!(DIRECTIONS.len(), 12);
        assert_eq!(DIRECTION_KEYS.len(), 12);
        assert_eq!(DIRECTION_KEYS, PYTHON_ORDER);
        for (direction, key) in DIRECTIONS.iter().zip(PYTHON_ORDER) {
            assert_eq!(direction.key, key);
        }
    }

    #[test]
    fn every_key_resolves() {
        for key in PYTHON_ORDER {
            let direction = get(key).unwrap_or_else(|| panic!("no direction {key}"));
            assert_eq!(direction.key, key);
            assert_eq!(get_or_default(key).key, key);
        }
    }

    #[test]
    fn unknown_keys_fall_back_to_en2fa() {
        let fallback = get("en2fa").unwrap();
        for key in ["", "nope", "EN2FA", "fa2de", "en2fa "] {
            assert_eq!(
                get_or_default(key).key,
                fallback.key,
                "fallback for {key:?}"
            );
            assert!(get(key).is_none(), "get({key:?}) should miss");
        }
    }

    #[test]
    fn entries_are_complete() {
        for direction in DIRECTIONS {
            assert!(!direction.label.is_empty(), "{}", direction.key);
            assert!(!direction.source.is_empty(), "{}", direction.key);
            assert!(!direction.target.is_empty(), "{}", direction.key);
            assert!(!direction.labels.authors.is_empty(), "{}", direction.key);
            assert!(
                !direction.labels.title_or_headings.is_empty(),
                "{}",
                direction.key
            );
            assert!(!direction.labels.subtitles.is_empty(), "{}", direction.key);
            assert!(!direction.labels.publisher.is_empty(), "{}", direction.key);
            // A truncated port shows up here rather than in a silent prompt.
            assert!(
                direction.system.len() > 200,
                "{}: system prompt is only {} bytes",
                direction.key,
                direction.system.len()
            );
        }
    }

    #[test]
    fn rtl_flags_track_the_language_codes() {
        for direction in DIRECTIONS {
            assert_eq!(
                direction.rtl,
                matches!(direction.target, "fa" | "ar"),
                "rtl for {}",
                direction.key
            );
            assert_eq!(
                direction.source_rtl,
                matches!(direction.source, "fa" | "ar"),
                "source_rtl for {}",
                direction.key
            );
        }
    }

    #[test]
    fn systems_name_their_target_and_carry_the_quality_rules() {
        for direction in DIRECTIONS {
            let title = language_title(direction.target);
            assert!(
                direction.system.contains(title),
                "{} never mentions {}",
                direction.key,
                title
            );
            assert!(
                direction.system.contains(QUALITY_COMMON),
                "{} lost the shared quality rules",
                direction.key
            );
            assert!(
                direction.system.ends_with(quality_target(direction.target)),
                "{} lost its target-specific rules",
                direction.key
            );
        }
    }

    #[test]
    fn language_names_are_the_python_display_names() {
        let en2fa = get("en2fa").unwrap();
        assert_eq!(en2fa.source_name(), "English");
        assert_eq!(en2fa.target_name(), "Persian (Farsi)");
        assert_eq!(language_name("fa"), "Persian (Farsi)");
        assert_eq!(language_name("ar"), "Arabic");
        assert_eq!(language_name("fr"), "French");
        assert_eq!(language_name("de"), "de");
        for direction in DIRECTIONS {
            assert_eq!(language_name(direction.source), direction.source_name());
            assert_eq!(language_name(direction.target), direction.target_name());
        }
    }

    #[test]
    fn labels_are_shared_per_target_language() {
        for direction in DIRECTIONS {
            for other in DIRECTIONS {
                if direction.target == other.target {
                    assert_eq!(
                        direction.labels, other.labels,
                        "{} vs {}",
                        direction.key, other.key
                    );
                }
            }
        }
    }

    #[test]
    fn quality_target_lookups() {
        assert!(quality_target("fa").starts_with("- Persian specifics:"));
        assert!(quality_target("ar").starts_with("- Arabic specifics:"));
        assert!(quality_target("fr").starts_with("- French specifics:"));
        assert!(quality_target("en").starts_with("- English specifics:"));
        assert_eq!(quality_target("de"), "");
        assert_eq!(quality_target(""), "");
    }

    #[test]
    fn shared_fragments_are_ported() {
        assert!(json_schema_part().starts_with(
            "You MUST return the output inside a valid JSON object with these exact keys:"
        ));
        assert!(json_schema_part().contains("\"body_text\""));
        assert!(json_schema_part().ends_with("}\n"));
        assert!(STRUCTURE_MARKER_RULES.starts_with("- The source may carry structure markers"));
        assert!(STRUCTURE_MARKER_RULES.contains("'[^12]'"));
        assert!(QC_SYSTEM.contains("meticulous bilingual translation reviewer"));
    }

    #[test]
    fn build_prompt_uses_the_direction_and_contexts() {
        let prompt = build_prompt("متن آزمایشی", "en2fa", "TAIL-TOKEN", "");
        assert!(
            prompt.starts_with(
                "Translate the following English text into fluent academic Persian (Farsi).\n"
            ),
            "{prompt}"
        );
        assert!(prompt.contains("TAIL-TOKEN"));
        assert!(prompt.contains("Continue seamlessly from where that context ends.\n"));
        assert!(prompt.ends_with("Text to translate:\nمتن آزمایشی"));
        // Persian targets get the punctuation rule, other targets do not.
        assert!(prompt.contains("- Persian punctuation must be natural:"));
        let french = build_prompt("x", "en2fr", "", "");
        assert!(!french.contains("- Persian punctuation must be natural:"));
        assert!(
            french.contains("Translate the following English text into fluent academic French.")
        );
        // Every builder prompt carries the structure rules and the JSON schema.
        for direction in DIRECTIONS {
            let prompt = build_prompt("t", direction.key, "", "");
            assert!(prompt.contains(STRUCTURE_MARKER_RULES), "{}", direction.key);
            assert!(prompt.contains(json_schema_part()), "{}", direction.key);
        }
    }

    #[test]
    fn build_prompt_appends_the_rich_context() {
        let prompt = build_prompt("t", "fa2en", "", "GLOSSARY-TOKEN");
        assert!(prompt.contains("BOOK CONTEXT — chapter, glossary and proper names"));
        assert!(prompt.contains("GLOSSARY-TOKEN"));
        assert!(prompt.contains("GLOSSARY-TOKEN\nText to translate:\n"));
        assert!(!build_prompt("t", "fa2en", "", "").contains("BOOK CONTEXT"));
    }

    #[test]
    fn image_and_hybrid_prompts_name_both_languages() {
        for direction in DIRECTIONS {
            let image = build_image_prompt(direction.key, "");
            assert!(image.contains("This is a scanned image of a book page."));
            assert!(
                image.contains(&format!(
                    "translate the {} text into fluent academic {}.\n",
                    direction.source_name(),
                    direction.target_name()
                )),
                "{}",
                direction.key
            );
            assert!(image.contains(STRUCTURE_MARKER_RULES));
            let with_context = build_image_prompt(direction.key, "GLOSSARY-TOKEN");
            assert!(with_context.contains("do not repeat this context:\nGLOSSARY-TOKEN\n"));

            let hybrid = build_hybrid_prompt("SRC-TEXT", direction.key, "");
            assert!(hybrid.contains("This page image is the ground truth."));
            assert!(hybrid.contains(&format!(
                "Below it is machine-extracted {} text",
                direction.source_name()
            )));
            assert!(hybrid.ends_with("\nEXTRACTED TEXT (may be flawed):\nSRC-TEXT"));
            assert!(build_hybrid_prompt("s", direction.key, "GLOSSARY-TOKEN")
                .contains("BOOK CONTEXT (glossary/names, do not repeat):\nGLOSSARY-TOKEN\n"));
        }
    }

    #[test]
    fn qc_prompt_joins_the_flagged_issues() {
        let issues = vec!["missing footnote".to_string(), "tense drift".to_string()];
        let prompt = build_qc_prompt("SRC", "TR", "fa2en", &issues, "GLOSSARY-TOKEN");
        assert!(prompt.contains("SOURCE TEXT (Persian (Farsi)):\n\"\"\"SRC\"\"\""));
        assert!(prompt.contains("TRANSLATION (English):\n\"\"\"TR\"\"\""));
        assert!(
            prompt.contains("fix if real:\n- missing footnote\n- tense drift\n"),
            "{prompt}"
        );
        assert!(prompt.contains("BOOK GLOSSARY/CONTEXT:\nGLOSSARY-TOKEN\n"));
        assert!(prompt.ends_with(
            "{\"ok\": false, \"issues\": [\"...\"], \"corrected_translation\": \"<full corrected translation>\"}"
        ));
        // No issues -> no block at all, matching Python's `if issues:`.
        let plain = build_qc_prompt("s", "t", "fa2en", &[], "");
        assert!(!plain.contains("AUTOMATIC CHECKS"));
        assert!(!plain.contains("BOOK GLOSSARY"));
    }

    #[test]
    fn builders_degrade_unknown_directions_to_en2fa() {
        assert_eq!(
            build_image_prompt("nope", ""),
            build_image_prompt("en2fa", "")
        );
        assert_eq!(
            build_hybrid_prompt("s", "nope", ""),
            build_hybrid_prompt("s", "en2fa", "")
        );
        assert_eq!(
            build_qc_prompt("s", "t", "", &[], ""),
            build_qc_prompt("s", "t", "en2fa", &[], "")
        );
        assert_eq!(
            build_prompt("t", "", "", ""),
            build_prompt("t", "en2fa", "", "")
        );
    }
}
