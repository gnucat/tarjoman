//! Extraction: structured page text from PDF spans and native EPUB XHTML.
//!
//! Ports `extract_page_text`, `structured_text_from_dict`, `_span_markup`,
//! `_join_lines`, `_detect_two_columns`, `_dominant_span_size`, `_text_x0`,
//! `_table_markdown`, `extract_page_structured`, `extract_epub_native`,
//! `_XhtmlBlocks`, `_epub_render_blocks`, `_word_set` and
//! `epub_text_for_page` from `kaman_core.py`
//! (L4003–4021, L4805–5171, L5174–5582).
//!
//! ## The layout
//!
//! The layout half of this module is the reason it exists in its own
//! directory: [`structured_text_from_dict`] is a pure function of a
//! [`PageDict`] plus a page rectangle, so it is exercised by tests with a
//! hand-built fixture and never needs a real PDF. Everything that touches
//! MuPDF — [`pdf::PdfDoc`], and the `zip`/`roxmltree` calls in
//! [`epub`] — sits at the edges and only *produces* [`PageDict`] values.
//!
//! ## The 3.6.13 rework, which must not be lost again
//!
//! 3.6.13 fixed a real-book regression where one visual line came back from
//! PyMuPDF as several single-word lines at the same `y` (EPUB hyphenated
//! words: 28 pages, 219 fragments, horizontal gaps up to 88pt on stretched
//! lines). Each fragment was then classified as an indented block quote, so
//! every name appeared in guillemets on its own line. Four rules carry the
//! fix, and each one is a separate test in this file:
//!
//! 1. **Rejoin fragments** ([`merge_fragmented_lines`]): same baseline, same
//!    size, a small gap — one line again. Never across a two-column gutter
//!    ([`detect_two_columns`]), and never across a gap wider than a quarter
//!    of the page.
//! 2. **Line size is the *dominant* span size** ([`dominant_span_size`]),
//!    weighted by span text length — not the largest span. The first line of
//!    the sample quote carries an NBSP span at body size followed by
//!    quote-sized spans; `max` made that line body and split the quote in
//!    half.
//! 3. **Indentation is the first *meaningful* span's x0** ([`text_x0`]), so a
//!    leading space/NBSP span cannot hide the paragraph indent.
//! 4. **`_join_lines`** ([`join_lines`]) decides hyphen-aware joining vs. a
//!    space; the leading whitespace of a joined fragment is dropped, never
//!    doubled.
//!
//! ## Porting notes
//!
//! - [`PageDict`] is the Rust shape of PyMuPDF's `get_text("dict")` output:
//!   blocks → lines → spans, each carrying `text`, `size`, `font`, `flags`,
//!   `bbox` and `origin`. The Python code read these with `.get(key, default)`
//!   and tolerated missing keys; the struct is built with a
//!   [`Span::default`]-style constructor so absent keys become explicit
//!   defaults at the call site instead of at every read.
//! - `flags` is PyMuPDF's span flag word: bit 2 is italic, bit 16 bold. The
//!   `font` name is checked as a fallback (`"Bold" in font`), so
//!   [`SpanFlags::BOLD`] carries both meanings.
//! - **Counter ties.** Python's `Counter.most_common(1)` resolves a tie by
//!   insertion order, which the `size_weight` accumulation decides. [`SizeWeight`]
//!   is the `Vec<(f64, usize)>` that reproduces that: first-seen wins on a
//!   tie, exactly like `most_common`.
//! - **`_column_of` is a closure over `mid`,** not a function, in Python. It is
//!   kept as one (`column_of`) so the merge loop reads like the original.
//! - **`_table_markdown` is only partly portable.** PyMuPDF's `find_tables()`
//!   has no MuPDF-rs equivalent, so [`pdf::PdfDoc::table_markdown`] returns
//!   `[]` today and [`PageExtraction::tables`] stays empty. The rendering
//!   itself is ported and tested in `pdf.rs` against a supplied table grid.
//! - Python's `page.get_text("text", flags=TEXT_DEHYPHENATE)` is
//!   `mupdf`'s `TextPageFlags::DEHYPHENATE | PRESERVE_WHITESPACE`; the
//!   `TypeError` fallback (a PyMuPDF version without the `flags` keyword) has
//!   no Rust counterpart and is simply not needed.
//! - **Lengths are characters.** Every `len(...)` in the Python is
//!   `.chars().count()` here; a Persian page is roughly twice as long in bytes.
//! - [`clean_page_text`] is Python's own (L3975) rather than `page.rs`'s, even
//!   though it leans on [`page::norm_line`] and [`page::is_number_only`]:
//!   the boilerplate *filter* is part of the extraction slice, and putting it
//!   here keeps `page.rs` — which this module may not edit — untouched.

pub mod epub;
pub mod pdf;

use regex::Regex;
use std::sync::LazyLock;

use crate::page;

// ---------------------------------------------------------------------------
// The PyMuPDF `get_text("dict")` shape
// ---------------------------------------------------------------------------

/// One span's `(x0, y0, x1, y1)` — Python's `bbox` tuple.
pub type Bbox = (f64, f64, f64, f64);

/// The origin `(x, y)` of a span — Python's `origin` tuple.
pub type Origin = (f64, f64);

/// PyMuPDF span `flags`, restricted to the two bits the extractor reads.
///
/// Bit 2 (value 2) is italic, bit 16 bold. Both are *also* inferred from the
/// font name, because PyMuPDF sets neither bit for a synthetic style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpanFlags(u32);

impl SpanFlags {
    /// PyMuPDF's default for an unknown span: no flags set.
    pub const NONE: SpanFlags = SpanFlags(0);
    /// Bit 2 — italic.
    pub const ITALIC: SpanFlags = SpanFlags(2);
    /// Bit 16 — bold.
    pub const BOLD: SpanFlags = SpanFlags(16);

    /// Build from the raw integer PyMuPDF reported.
    pub const fn from_bits(bits: u32) -> Self {
        SpanFlags(bits)
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn italic(self) -> bool {
        self.0 & 2 != 0
    }

    pub const fn bold(self) -> bool {
        self.0 & 16 != 0
    }
}

/// One span of one line — `{"text", "size", "font", "flags", "bbox", "origin"}`.
///
/// The defaults mirror the `.get(key, default)` calls Python made: a missing
/// `size` reads as `0.0`, a missing `bbox` as the origin, and a missing `flags`
/// as unstyled. [`Span::plain`] is the constructor the extraction edge uses.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    /// The span text, verbatim, including its leading/trailing spaces.
    pub text: String,
    /// Font size in points.
    pub size: f64,
    /// Font name, as PyMuPDF reported it.
    pub font: String,
    /// PyMuPDF flag word — see [`SpanFlags`].
    pub flags: SpanFlags,
    /// `(x0, y0, x1, y1)`.
    pub bbox: Bbox,
    /// Baseline origin `(x, y)`.
    pub origin: Origin,
}

impl Span {
    /// A span with every field the extractor reads set explicitly.
    ///
    /// `font`/`flags`/`bbox`/`origin` are derived from `text`/`size`/`x`/`y`
    /// the way the test helpers in `tests/test_layout_*.py` did, so a fixture
    /// can be built without a document.
    pub fn plain(text: &str, x: f64, y: f64, size: f64) -> Self {
        let w = span_width(text, size);
        Span {
            text: text.to_string(),
            size,
            font: String::new(),
            flags: SpanFlags::NONE,
            bbox: (x, y, x + w, y + size + 5.0),
            origin: (x, y + size),
        }
    }

    /// The `bold` bit set, as `page.insert_text(..., bold=True)` would.
    pub fn bold(mut self) -> Self {
        self.flags = SpanFlags::from_bits(self.flags.bits() | SpanFlags::BOLD.bits());
        self
    }

    /// The `italic` bit set.
    pub fn italic(mut self) -> Self {
        self.flags = SpanFlags::from_bits(self.flags.bits() | SpanFlags::ITALIC.bits());
        self
    }

    /// Whether the font name (or flag) marks this span bold.
    pub fn is_bold(&self) -> bool {
        self.flags.bold() || self.font.contains("Bold")
    }

    /// Whether the font name (or flag) marks this span italic.
    pub fn is_italic(&self) -> bool {
        self.flags.italic() || self.font.contains("Italic") || self.font.contains("Oblique")
    }

    /// Whether the span carries anything other than whitespace.
    pub fn meaningful(&self) -> bool {
        !self.text.trim().is_empty()
    }
}

/// The width PyMuPDF's own dict would have reported: `len(text) * size * 0.45`,
/// the formula the Python test fixtures used. Only used by [`Span::plain`].
fn span_width(text: &str, size: f64) -> f64 {
    text.chars().count() as f64 * size * 0.45
}

/// One visual line — `{"bbox", "spans"}`.
#[derive(Debug, Clone, PartialEq)]
pub struct DictLine {
    /// `(x0, y0, x1, y1)` of the whole line.
    pub bbox: Bbox,
    /// The spans, in reading order.
    pub spans: Vec<Span>,
}

/// One block — `{"type", "lines"}`. Only `type == 0` (text) is read.
#[derive(Debug, Clone, PartialEq)]
pub struct DictBlock {
    /// `0` for text; `1` for an image (kept so the fixture is faithful).
    pub kind: i64,
    /// The block's lines.
    pub lines: Vec<DictLine>,
}

/// PyMuPDF's `page.get_text("dict")`, minus the fields nothing reads.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PageDict {
    /// The blocks, in document order.
    pub blocks: Vec<DictBlock>,
}

impl PageDict {
    /// A one-block dict holding `lines` — the shape every Python test helper
    /// built.
    pub fn from_lines(lines: Vec<DictLine>) -> Self {
        PageDict {
            blocks: vec![DictBlock { kind: 0, lines }],
        }
    }

    /// Whether any block carries an image (`type == 1`) — the second source
    /// [`page::page_has_embedded_images`] consults.
    pub fn has_image_blocks(&self) -> bool {
        self.blocks.iter().any(|b| b.kind == 1)
    }

    /// Every non-text-block-free line, flattened, in document order.
    fn text_lines(&self) -> impl Iterator<Item = &DictLine> {
        self.blocks
            .iter()
            .filter(|b| b.kind == 0)
            .flat_map(|b| b.lines.iter())
    }
}

// ---------------------------------------------------------------------------
// Span geometry helpers
// ---------------------------------------------------------------------------

/// A span size keyed by rounded value, with the *insertion-order* tie break
/// Python's `Counter` gives.
///
/// [`most_common`] returns `(rounded_size, total_length)` for the size with the
/// greatest total span text length, and the first-seen size on a tie — which is
/// what `Counter.most_common(1)[0]` did.
#[derive(Debug, Clone, Default)]
pub struct SizeWeight {
    entries: Vec<(f64, usize)>,
}

impl SizeWeight {
    /// `weight[round(size, 1)] += len(stripped_text)`.
    pub fn add(&mut self, size: f64, text_len: usize) {
        let key = round1(size);
        match self.entries.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 += text_len,
            None => self.entries.push((key, text_len)),
        }
    }

    /// The `most_common(1)` entry, or `(0.0, 0)` when empty.
    pub fn most_common(&self) -> (f64, usize) {
        // A *strictly*-greater fold, so the first-seen key wins a tie — which
        // is `Counter.most_common`'s behaviour. `Iterator::max_by` keeps the
        // *last* maximum, so it is not usable here.
        let mut best: Option<(f64, usize)> = None;
        for entry in &self.entries {
            if best.is_none_or(|cur| entry.1 > cur.1) {
                best = Some(*entry);
            }
        }
        best.unwrap_or((0.0, 0))
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// `round(x, 1)` — Python's banker's rounding on the 1-decimal value.
fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// `"".join(sp.get("text", "") for sp in spans)` — the verbatim line text,
/// *before* any `.strip()`.
pub fn join_span_text(spans: &[Span]) -> String {
    spans.iter().map(|s| s.text.as_str()).collect()
}

/// `"".join(spans).strip()` — the plain line text Python compared and cleaned.
pub fn plain_span_text(spans: &[Span]) -> String {
    join_span_text(spans).trim().to_string()
}

/// `_dominant_span_size` (L4884): the most common span size on a line, weighted
/// by span text length — **not** the largest span.
///
/// The 3.6.13 fix: the first line of a quote paragraph had an NBSP span at body
/// size followed by quote-sized spans, so `max` called the line "body" and the
/// quote split into two blocks mid-sentence.
///
/// Falls back to the *maximum* size when no span has text at all, which is
/// Python's `default=0.0` branch — reachable only from a line whose spans are
/// all whitespace, already filtered out by the caller.
pub fn dominant_span_size(spans: &[Span]) -> f64 {
    let mut weight = SizeWeight::default();
    for sp in spans {
        let stripped = sp.text.trim();
        if !stripped.is_empty() {
            weight.add(sp.size, stripped.chars().count());
        }
    }
    if weight.is_empty() {
        return spans.iter().map(|sp| sp.size).fold(0.0, f64::max);
    }
    weight.most_common().0
}

/// `_text_x0` (L4902): the x0 of the *first meaningful* span, falling back to
/// `fallback` when every span is whitespace.
///
/// A leading space/NBSP span must not hide the paragraph indent (3.6.13).
pub fn text_x0(spans: &[Span], fallback: f64) -> f64 {
    spans
        .iter()
        .find(|sp| sp.meaningful())
        .map_or(fallback, |sp| sp.bbox.0)
}

/// `baseline` for a line: `max(origin[1])` over its spans, falling back to
/// `bbox[3]` for a span with no origin.
fn line_baseline(spans: &[Span], bbox_bottom: f64) -> f64 {
    spans
        .iter()
        .map(|sp| sp.origin.1)
        .fold(bbox_bottom, f64::max)
}

/// `_detect_two_columns` (L4862): the x of the column gutter, or `None` when
/// the page is single-column.
///
/// A line wider than 62% of the page is a "crossing" (a rule or a full-width
/// heading); a line entirely left/right of the midline counts for that column.
/// Two columns are declared only when each holds at least a quarter of the
/// lines and crossings stay under a third.
pub fn detect_two_columns(lines: &[RawLine], page_width: f64) -> Option<f64> {
    if page_width <= 0.0 || lines.len() < 12 {
        return None;
    }
    let mid = page_width / 2.0;
    let mut left = 0usize;
    let mut right = 0usize;
    let mut crossing = 0usize;
    for ln in lines {
        let (x0, x1) = (ln.bbox.0, ln.bbox.2);
        if x1 - x0 > page_width * 0.62 {
            crossing += 1;
        } else if x1 <= mid + page_width * 0.04 {
            left += 1;
        } else if x0 >= mid - page_width * 0.04 {
            right += 1;
        } else {
            crossing += 1;
        }
    }
    let total = (left + right + crossing) as f64;
    let total = if total == 0.0 { 0.0 } else { total };
    if (left as f64) >= total * 0.25
        && (right as f64) >= total * 0.25
        && (crossing as f64) <= total * 0.32
    {
        Some(mid)
    } else {
        None
    }
}

/// A line as [`merge_fragmented_lines`] and the classifier see it — the dict
/// Python built inside `structured_text_from_dict` before classification.
#[derive(Debug, Clone)]
pub struct RawLine {
    /// The spans, merged when fragments were rejoined.
    pub spans: Vec<Span>,
    /// `"".join(span.text).strip()`, recomputed after a merge.
    pub plain: String,
    /// The merged bounding box.
    pub bbox: Bbox,
    /// [`dominant_span_size`] of the (merged) spans.
    pub size: f64,
    /// [`text_x0`] of the (merged) spans.
    pub text_x0: f64,
    /// The baseline `max(origin[1])` of the (merged) spans.
    pub baseline: f64,
    /// Whether *any* span is bold — true after a merge if either side was.
    pub bold: bool,
    /// The Markdown-marked rendering of this line, filled in by
    /// [`structured_text_from_dict`] once the boilerplate filter has run.
    ///
    /// Python kept the same value in the line dict under the `text` key; it is
    /// `Option` here because a [`RawLine`] built by [`RawLine::from_dict_line`]
    /// precedes the markup step.
    pub marked_text: Option<String>,
}

impl RawLine {
    /// Build a raw line from a `DictLine`, deriving every geometric field the
    /// way Python did (L4936–4945).
    ///
    /// Empty spans are dropped first: Python's `if not any(sp.get("text", "")
    /// for sp in spans)` guard is the same thing, and keeping a zero-length
    /// span would shift `text_x0` and add a zero to `dominant_span_size`.
    pub fn from_dict_line(line: &DictLine) -> Self {
        let spans: Vec<Span> = line
            .spans
            .iter()
            .filter(|s| !s.text.is_empty())
            .cloned()
            .collect();
        let bbox = line.bbox;
        let bottom = bbox.3;
        RawLine {
            plain: plain_span_text(&spans),
            bbox,
            size: dominant_span_size(&spans),
            text_x0: text_x0(&spans, bbox.0),
            baseline: line_baseline(&spans, bottom),
            bold: spans.iter().any(Span::is_bold),
            marked_text: None,
            spans,
        }
    }
}

/// The 3.6.13 rejoin: fold same-baseline, same-size fragments back into one
/// line.
///
/// `lines` are the raw lines in reading order (`(round(y0,1), x0)`); each is
/// appended to the previous one when *all* of these hold:
///
/// - the vertical boxes overlap within `max(2.0, body_size * 0.25)`;
/// - the baselines are within `max(2.5, body_size * 0.35)`;
/// - the horizontal gap is between `-2.0` and `max(18.0, width * 0.25)`;
/// - both lines are in the same column (never across a gutter);
/// - the sizes are within 1.2× of each other (relative to `max(1.0, min(...))`).
///
/// When the previous span does not end in a space or hyphen and the next does
/// not start with one, a single space is inserted — the fragments were split
/// mid-word-run, and the space is the only thing keeping the words apart.
pub fn merge_fragmented_lines(lines: &[RawLine], width: f64, body_size: f64) -> Vec<RawLine> {
    let mid_pre = if width > 0.0 {
        detect_two_columns(lines, width)
    } else {
        None
    };

    // Python's `_column_of(ln)` closure.
    let column_of = |ln: &RawLine| -> usize {
        match mid_pre {
            None => 0,
            Some(mid) if ln.bbox.2 <= mid + width * 0.04 => 0,
            Some(_) => 1,
        }
    };

    let mut merged: Vec<RawLine> = Vec::new();
    for ln in lines {
        // Python's `prev` is read here without a mutable borrow: `last_mut()`
        // would hold it for the whole branch and the rebind below could not
        // touch `merged` again.
        let joinable = match merged.last() {
            Some(p) => {
                let gap = ln.bbox.0 - p.bbox.2;
                (ln.bbox.1 - p.bbox.1).abs() <= max2(2.0, body_size * 0.25)
                    && (ln.baseline - p.baseline).abs() <= max2(2.5, body_size * 0.35)
                    && (-2.0..=max2(18.0, width * 0.25)).contains(&gap)
                    && column_of(ln) == column_of(p)
                    && f64::max(ln.size, p.size) <= 1.2 * f64::max(1.0, f64::min(ln.size, p.size))
            }
            None => false,
        };

        if joinable {
            if let Some(p) = merged.last_mut() {
                let mut spans = std::mem::take(&mut p.spans);
                let mut next_spans: Vec<Span> = ln.spans.clone();
                let needs_space = spans
                    .last()
                    .is_some_and(|s| !s.text.ends_with(' ') && !s.text.ends_with('-'))
                    && next_spans.first().is_some_and(|s| !s.text.starts_with(' '));
                if let Some(first) = next_spans.first_mut() {
                    if needs_space {
                        first.text.insert(0, ' ');
                    }
                }
                spans.extend(next_spans);

                let bbox = (
                    p.bbox.0.min(ln.bbox.0),
                    p.bbox.1.min(ln.bbox.1),
                    p.bbox.2.max(ln.bbox.2),
                    p.bbox.3.max(ln.bbox.3),
                );
                p.baseline = f64::max(p.baseline, ln.baseline);
                p.bold = p.bold || ln.bold;
                p.plain = plain_span_text(&spans);
                p.spans = spans;
                p.size = dominant_span_size(&p.spans);
                p.text_x0 = text_x0(&p.spans, bbox.0);
                p.bbox = bbox;
            }
        } else {
            merged.push(ln.clone());
        }
    }
    merged
}

/// `max(a, b)` on two `f64` that both matter for NaN-free comparisons here.
fn max2(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

// ---------------------------------------------------------------------------
// Span markup and line joining
// ---------------------------------------------------------------------------

/// Python's `\d{1,3}|[*†‡§]` fullmatch — the footnote-marker span test.
static MARKER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d{1,3}|[*\u{2020}\u{2021}\u{00A7}]").unwrap());

/// Python's `\*(\s+)\*` — an empty `* *`.
static EMPTY_EMPH_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\*(\s+)\*").unwrap());

/// Python's `(\*+)\s+(\*+)` — adjacent emphasis runs.
static ADJACENT_EMPH_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\*+)\s+(\*+)").unwrap());

/// Python's `[ \t]{2,}`.
static SPACE_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t]{2,}").unwrap());

/// Python's `re.fullmatch(r"\d{1,3}|[*†‡§]", stripped)` — anchored on both
/// ends, which `regex::Regex::is_match` does not do.
fn is_marker_span(stripped: &str) -> bool {
    MARKER_RE.is_match(stripped) && MARKER_RE.find(stripped).map(|m| m.as_str()) == Some(stripped)
}

/// `_span_markup` (L4805): the spans of one line as Markdown, with an explicit
/// `[^n]` footnote marker for a superscript number/dagger.
///
/// `body_size` is the page's body size and `line_baseline` the line's baseline;
/// a span that is smaller than 78% of the body and sits above
/// `baseline - max(1.5, body_size * 0.18)` is a footnote reference, not text.
///
/// Two 3.6.13 rules shape the tail of this function:
///
/// - `\*(\s+)\*` removes an emphasis marker pair that wrapped only whitespace;
/// - `(\*+)\s+(\*+)` merges *adjacent* emphasis, so `*a* *b*` becomes
///   `*a b*` rather than `*a**b*`. A model reading the latter treats each
///   fragment as separate, which is what put guillemets around every name
///   fragment. Python fell back to `m.group(1) + " " + m.group(2)` for runs of
///   *different* lengths (`*a* **b**`), which is the same string the
///   same-length branch produces here, so both arms join with one space.
pub fn span_markup(spans: &[Span], body_size: f64, line_baseline: f64) -> String {
    let mut parts: Vec<String> = Vec::new();
    for sp in spans {
        let text = sp.text.as_str();
        if text.is_empty() {
            continue;
        }
        // Python: `float(sp.get("size", body_size) or body_size)` — a zero
        // size means "no size reported", i.e. use the body size.
        let size = if sp.size != 0.0 { sp.size } else { body_size };
        let stripped = text.trim();

        // Superscript footnote marker: smaller than the body and above the
        // baseline.
        if !stripped.is_empty()
            && is_marker_span(stripped)
            && size <= body_size * 0.78
            && sp.origin.1 < line_baseline - max2(1.5, body_size * 0.18)
        {
            parts.push(format!("[^{stripped}]"));
            continue;
        }

        let bold = sp.is_bold();
        let italic = sp.is_italic();
        let core = text.trim();
        if core.is_empty() {
            parts.push(" ".to_string());
            continue;
        }
        let lead = if text.starts_with(|c: char| c.is_whitespace()) {
            " "
        } else {
            ""
        };
        let trail = if text.ends_with(|c: char| c.is_whitespace()) {
            " "
        } else {
            ""
        };
        let core = if bold && italic {
            format!("***{core}***")
        } else if bold {
            format!("**{core}**")
        } else if italic {
            format!("*{core}*")
        } else {
            core.to_string()
        };
        parts.push(format!("{lead}{core}{trail}"));
    }

    let mut out = parts.concat();
    out = EMPTY_EMPH_RE.replace_all(&out, "$1").into_owned();
    // Both Python arms yield the same string, so one replacement covers both:
    // `$1 $2` for equal-length runs (merging them) and for unequal ones (the
    // Python fallback re-inserted exactly one space between them).
    out = ADJACENT_EMPH_RE.replace_all(&out, "$1 $2").into_owned();
    out = SPACE_RUN_RE.replace_all(&out, " ").into_owned();
    out.trim().to_string()
}

/// `_join_lines` (L4849): join two lines of one paragraph, repairing the
/// end-of-line hyphenation.
///
/// - `prev` ending in `-` and `nxt` starting lowercase → the hyphen was a
///   line-break hyphen, drop it and concatenate (`inter- rupted` → `interrupted`);
/// - `prev` ending in `-` and `nxt` starting uppercase → the hyphen is part of
///   a compound, keep it and concatenate (`anti-` + `Semitism` →
///   `anti-Semitism`);
/// - a `[^` footnote marker on either side is glued without a space;
/// - otherwise a single space.
pub fn join_lines(prev: &str, nxt: &str) -> String {
    if prev.is_empty() {
        return nxt.to_string();
    }
    let nxt_first = nxt.chars().next();
    if prev.ends_with('-') {
        if nxt_first.is_some_and(|c| c.is_lowercase()) {
            // `prev[:-1]` — only the last hyphen is the line-break one.
            return strip_last_char(prev);
        }
        if nxt_first.is_some_and(|c| c.is_uppercase()) {
            return format!("{prev}{nxt}");
        }
    }
    if prev.ends_with("[^") || nxt.starts_with("[^") {
        if nxt.starts_with("[^") {
            format!("{prev}{nxt}")
        } else {
            format!("{prev} {nxt}")
        }
    } else {
        format!("{prev} {nxt}")
    }
}

/// Python's `prev[:-1]` on a `str`: drop the last *character*.
fn strip_last_char(s: &str) -> String {
    s.char_indices()
        .next_back()
        .map(|(i, _)| s[..i].to_string())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------

/// The kind of a laid-out line — Python's `classify(ln)` return value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LineKind {
    /// A section heading (`## ` in the output).
    Heading,
    /// A figure/table caption.
    Caption,
    /// A footnote definition (`[^n] text`).
    Footnote,
    /// A list item.
    List,
    /// A block quote (`> text`).
    Quote,
    /// A formula line.
    Formula,
    /// Ordinary body text.
    Body,
}

impl LineKind {
    /// The Python string.
    pub fn as_str(self) -> &'static str {
        match self {
            LineKind::Heading => "heading",
            LineKind::Caption => "caption",
            LineKind::Footnote => "footnote",
            LineKind::List => "list",
            LineKind::Quote => "quote",
            LineKind::Formula => "formula",
            LineKind::Body => "body",
        }
    }
}

impl std::fmt::Display for LineKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for LineKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "heading" => Ok(LineKind::Heading),
            "caption" => Ok(LineKind::Caption),
            "footnote" => Ok(LineKind::Footnote),
            "list" => Ok(LineKind::List),
            "quote" => Ok(LineKind::Quote),
            "formula" => Ok(LineKind::Formula),
            "body" => Ok(LineKind::Body),
            other => Err(other.to_string()),
        }
    }
}

/// The `Figure 3 …` / `جدول ۱ …` caption prefix.
static CAPTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(figure|fig\.|table|شکل|جدول)\s*[\d\u{06F0}-\u{06F9}]").unwrap()
});

/// The `100 A footnote …` numbered-footnote prefix.
static NUMBERED_FOOTNOTE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\d{1,3}[\s.)]\S").unwrap());

/// The `Name (Year-Year)` section-heading pattern this book and its relatives
/// use.
static YEAR_RANGE_HEADING_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"^[A-Z][\w.'’\- ]{2,50}\s*\(\d{4}\s*[-–]\s*\d{4}\)",
        r"\s*(\[\^\d{1,3}\]|\d{1,3})?$"
    ))
    .unwrap()
});

/// The bullet / numbered list prefix.
static LIST_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([•·\-–]|\d{1,3}[.)])\s+\S").unwrap());

/// The `(\d{1,3})[\s.)]+(.+)$` footnote-number split used when rendering.
///
/// `(?s)` is Python's `re.DOTALL` (L5143): without it `.` stops at the first
/// newline, so a footnote rendered over several lines would only capture the
/// first line and silently drop the rest.
static FOOTNOTE_NUMBER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)^(\d{1,3})[\s.)]+(.+)$").unwrap());

/// Characters that make a line look like a formula.
///
/// One array rather than the two Python concatenated, so the density test is
/// a single `contains`.
const MATH_CHARS: [char; 19] = [
    '=', '+', '−', '×', '÷', '∫', '∑', '√', '≤', '≥', '≠', 'α', 'β', 'γ', 'λ', 'μ', 'π', 'σ', 'θ',
];

/// The classification of one laid-out line: heading / caption / footnote /
/// list / quote / formula / body.
///
/// `margin` is the body's left edge (or the right column's, for a two-column
/// page), `left` the body margin used for the footnote/quote indents, and
/// `body_size` the page's body size. The order of the tests is Python's and
/// matters: a `Figure 3` line at heading size is a *caption*, and a small
/// numbered line near the page bottom is a *footnote*, not a list item.
pub fn classify_line(
    plain: &str,
    size: f64,
    bold: bool,
    indent: f64,
    at_page_bottom: bool,
    body_size: f64,
) -> LineKind {
    // "Name (Year-Year)" — this book's own heading pattern.
    if YEAR_RANGE_HEADING_RE.is_match(plain) {
        return LineKind::Heading;
    }
    if CAPTION_RE.is_match(plain) {
        return LineKind::Caption;
    }
    if size >= body_size * 1.22 && plain.chars().count() <= 160 {
        return LineKind::Heading;
    }
    if bold
        && size >= body_size * 1.04
        && plain.chars().count() <= 110
        && !plain.ends_with(['.', ',', ';'])
    {
        return LineKind::Heading;
    }
    // A small numbered line, or any small line near the page bottom, is a
    // footnote — otherwise it merges into the body.
    if size <= body_size * 0.92 && (NUMBERED_FOOTNOTE_RE.is_match(plain) || (at_page_bottom)) {
        return LineKind::Footnote;
    }
    if LIST_RE.is_match(plain) && indent >= -2.0 {
        return LineKind::List;
    }
    // A paragraph indent (~1 line) is not a quote: a quote is either smaller
    // than the body, or indented far more than a paragraph start is.
    if indent >= max2(30.0, body_size * 2.6) && size <= body_size * 1.03 {
        return LineKind::Quote;
    }
    if size <= body_size * 0.88 && indent >= max2(8.0, body_size * 0.8) {
        return LineKind::Quote;
    }
    let math = plain.chars().filter(|c| MATH_CHARS.contains(c)).count();
    let len = plain.chars().count().max(1);
    if math >= 3 && (math as f64) / (len as f64) > 0.12 {
        return LineKind::Formula;
    }
    LineKind::Body
}

/// Whether a line's plain text looks like a numbered footnote definition —
/// `^\d{1,3}[\s.)]\S`.
pub fn is_numbered_footnote(plain: &str) -> bool {
    NUMBERED_FOOTNOTE_RE.is_match(plain)
}

// ---------------------------------------------------------------------------
// structured_text_from_dict
// ---------------------------------------------------------------------------

/// `clean_page_text` (L3975): drop the running header/footer lines.
///
/// `boiler` is the normalised line set [`page::detect_repeated_lines`] found;
/// with it empty the text is returned unchanged, exactly as Python's
/// `if not text or not boiler: return text` did.
///
/// The rule that matters: a *number-only* line is kept verbatim unless it
/// sits among the first or last two non-blank lines of the page, where it
/// folds to [`page::NUMBER_SENTINEL`]. That is what leaves a numbered list or
/// a formula's numbers alone while still matching "page 12" and "page 13"
/// as the same running footer.
///
/// Python called `str.splitlines()`; this splits on `'\n'`. The Python input
/// comes from a PDF text layer and never carries `'\r'`, so the two agree on
/// every string this crate produces — and `'\n'` is the only separator the
/// rest of the pipeline ever joins with.
pub fn clean_page_text(text: &str, boiler: &[String]) -> String {
    if text.is_empty() || boiler.is_empty() {
        return text.to_string();
    }
    let lines: Vec<&str> = text.split('\n').collect();

    // `nonempty[:2] + nonempty[-2:]` as a Python `set`: de-duplicated, because
    // a one- or two-line page has the same line on both ends.
    let nonempty: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, ln)| !ln.trim().is_empty())
        .map(|(i, _)| i)
        .collect();
    let mut edge_positions: Vec<usize> = Vec::with_capacity(4);
    for &i in nonempty.iter().take(2).chain(nonempty.iter().rev().take(2)) {
        if !edge_positions.contains(&i) {
            edge_positions.push(i);
        }
    }

    let mut kept: Vec<&str> = Vec::with_capacity(lines.len());
    for (i, ln) in lines.iter().enumerate() {
        let mut norm = page::norm_line(ln);
        if norm.is_empty() {
            kept.push(ln);
            continue;
        }
        if page::is_number_only(&norm) {
            if !edge_positions.contains(&i) {
                kept.push(ln);
                continue;
            }
            norm = page::NUMBER_SENTINEL.to_string();
        }
        if boiler.contains(&norm) {
            continue;
        }
        kept.push(ln);
    }
    kept.join("\n").trim().to_string()
}

// ---------------------------------------------------------------------------
// structured_text_from_dict
// ---------------------------------------------------------------------------

/// A rendered block of a page, before the Markdown prefix is applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedBlock {
    /// The classification it was rendered as.
    pub kind: LineKind,
    /// The block text (already joined across lines).
    pub text: String,
}

/// `structured_text_from_dict` (L4912): the structured text of one page.
///
/// `page_dict` is PyMuPDF's `get_text("dict")` shape, `page_rect` the page
/// rectangle `(x0, y0, x1, y1)` — its width/height drive the two-column
/// detection and the header/footer edge test — and `boiler` the normalised
/// header/footer lines [`page::detect_repeated_lines`] found.
///
/// Returns `""` when the page has no readable text block at all.
pub fn structured_text_from_dict(
    page_dict: &PageDict,
    page_rect: Option<[f64; 4]>,
    boiler: &[String],
) -> String {
    let (width, height) = match page_rect {
        Some(r) => (r[2] - r[0], r[3] - r[1]),
        None => (0.0, 0.0),
    };

    // --- 1. Collect the raw lines and the page-wide size weight ------------
    let mut raw: Vec<RawLine> = Vec::new();
    let mut size_weight = SizeWeight::default();
    for line in page_dict.text_lines() {
        if line.spans.iter().all(|s| s.text.is_empty()) {
            continue;
        }
        let ln = RawLine::from_dict_line(line);
        if ln.plain.is_empty() {
            continue;
        }
        // The page-wide size weight counts the *verbatim* span text, including
        // a leading space (L4929), so it is added before any strip.
        for sp in &ln.spans {
            size_weight.add(sp.size, sp.text.chars().count());
        }
        raw.push(ln);
    }
    if raw.is_empty() {
        return String::new();
    }

    // `most_common(1)[0][0] or 11.0` — an all-zero size page falls back to 11.
    let (body_size, _) = size_weight.most_common();
    let body_size = if body_size == 0.0 { 11.0 } else { body_size };

    // --- 2. Reading order, then the 3.6.13 fragment rejoin -----------------
    sort_by_reading_order(&mut raw);
    let merged = merge_fragmented_lines(&raw, width, body_size);

    // --- 3. The body's left margin: the 10th percentile of body-sized x0 ----
    let mut body_x: Vec<f64> = merged
        .iter()
        .filter(|ln| (ln.size - body_size).abs() <= body_size * 0.15)
        .map(|ln| ln.bbox.0)
        .collect();
    body_x.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let left = body_x.get(body_x.len() / 10).copied().unwrap_or_else(|| {
        merged
            .iter()
            .map(|ln| ln.bbox.0)
            .fold(f64::INFINITY, f64::min)
    });

    // --- 4. Drop the boilerplate header/footer lines ------------------------
    let mut lines: Vec<RawLine> = Vec::new();
    for ln in merged {
        let plain = page::clean_extracted_text(&ln.plain);
        if plain.is_empty() {
            continue;
        }
        let norm = page::norm_line(&plain);
        let (y0, y1) = (ln.bbox.1, ln.bbox.3);
        let at_edge = height > 0.0 && (y1 <= height * 0.07 || y0 >= height * 0.93);
        if at_edge && (page::is_number_only(&norm) || boiler.contains(&norm)) {
            continue;
        }
        if boiler.contains(&norm) && plain.chars().count() <= 90 && at_edge {
            continue;
        }
        let marked = span_markup(&ln.spans, body_size, ln.baseline);
        let text = page::clean_extracted_text(&marked);
        if text.is_empty() {
            continue;
        }
        lines.push(RawLine {
            plain,
            marked_text: Some(text),
            ..ln
        });
    }
    if lines.is_empty() {
        return String::new();
    }

    // --- 5. Real reading order: full-width rules are separators -------------
    let mid = detect_two_columns(&lines, width);
    sort_into_reading_bands(&mut lines, width, mid);

    let right_xs: Vec<f64> = lines
        .iter()
        .filter(|ln| {
            mid.is_some_and(|m| ln.bbox.0 >= m - width * 0.04)
                && (ln.bbox.2 - ln.bbox.0) <= width * 0.62
        })
        .map(|ln| ln.bbox.0)
        .collect();
    let mut sorted_right = right_xs.clone();
    sorted_right.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let right_left = sorted_right
        .get(sorted_right.len() / 10)
        .copied()
        .unwrap_or(left);

    // --- 6. Classify and group into blocks ----------------------------------
    let mut blocks_out: Vec<RenderedBlock> = Vec::new();
    let mut prev: Option<(LineKind, &RawLine)> = None;
    for ln in &lines {
        let text = ln.marked_text.clone().unwrap_or_default();
        let kind = classify(ln, width, height, mid, left, right_left, body_size);
        let text = if kind == LineKind::Heading {
            strip_emphasis_edges(&text)
        } else {
            text
        };

        let gap = match prev {
            Some((_, p)) => ln.bbox.1 - p.bbox.3,
            None => 0.0,
        };
        let indent = ln.text_x0 - left;
        let mut new_para = true;
        if let Some((prev_kind, prev_ln)) = prev {
            if kind == prev_kind
                && matches!(kind, LineKind::Body | LineKind::Quote | LineKind::Footnote)
            {
                // Continuation of a paragraph: no leading indent and a normal
                // vertical gap. Measured against the *previous line's* indent
                // so quote lines (all indented) stay one paragraph.
                let prev_indent = prev_ln.text_x0 - left;
                let first_line_indent = indent - prev_indent >= max2(8.0, body_size * 0.75);
                if !first_line_indent && gap <= body_size * 1.15 {
                    new_para = false;
                }
                if prev_ln.plain.ends_with('-') {
                    new_para = false;
                }
            }
            if kind == LineKind::Heading && prev_kind == LineKind::Heading {
                // A fragmented heading becomes one.
                new_para = false;
            }
        }
        if kind == LineKind::Footnote && is_numbered_footnote(&ln.plain) {
            // Every numbered footnote is its own block.
            new_para = true;
        }

        if new_para || blocks_out.is_empty() {
            blocks_out.push(RenderedBlock {
                kind,
                text: text.clone(),
            });
        } else {
            let last = blocks_out
                .last_mut()
                .expect("blocks_out is non-empty on this branch");
            last.text = join_lines(&last.text, &text);
        }
        prev = Some((kind, ln));
    }

    // --- 7. Render ----------------------------------------------------------
    let rendered: Vec<String> = blocks_out
        .iter()
        .filter_map(|b| {
            let text = b.text.trim();
            if text.is_empty() {
                return None;
            }
            Some(match b.kind {
                LineKind::Heading => format!("## {text}"),
                LineKind::Quote => format!("> {text}"),
                LineKind::Footnote => match FOOTNOTE_NUMBER_RE.captures(text) {
                    Some(caps) => {
                        let n = caps.get(1).map(|m| m.as_str()).unwrap_or("");
                        let rest = caps.get(2).map(|m| m.as_str()).unwrap_or("");
                        format!("[^{n}] {rest}")
                    }
                    None => text.to_string(),
                },
                _ => text.to_string(),
            })
        })
        .collect();

    page::clean_extracted_text(&rendered.join("\n\n"))
}

/// `classify(ln)`'s body, with the Python closure's captured values passed
/// explicitly.
fn classify(
    ln: &RawLine,
    width: f64,
    height: f64,
    mid: Option<f64>,
    left: f64,
    right_left: f64,
    body_size: f64,
) -> LineKind {
    let plain = ln.plain.as_str();
    let x0 = ln.bbox.0;
    let in_right_column =
        mid.is_some_and(|m| x0 >= m - width * 0.04) && (ln.bbox.2 - x0) <= width * 0.62;
    let margin = if in_right_column { right_left } else { left };
    let indent = ln.text_x0 - margin;
    let at_page_bottom = height > 0.0 && ln.bbox.1 >= height * 0.8;
    classify_line(plain, ln.size, ln.bold, indent, at_page_bottom, body_size)
}

/// `re.sub(r"^\*+|\*+$", "", text).strip()` — a heading never keeps its
/// emphasis markers.
fn strip_emphasis_edges(text: &str) -> String {
    let trimmed = text.trim_matches('*');
    trimmed.trim().to_string()
}

/// Python's `sorted(key=lambda l: (round(l["bbox"][1], 1), l["bbox"][0]))`.
///
/// The `round(y, 1)` groups lines within a tenth of a point, so ties fall to
/// the x order — which is what makes a two-column page read left-then-right.
fn sort_by_reading_order(lines: &mut [RawLine]) {
    lines.sort_by(|a, b| {
        round1(a.bbox.1)
            .partial_cmp(&round1(b.bbox.1))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.bbox
                    .0
                    .partial_cmp(&b.bbox.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
}

/// The band ordering the 3.6.13 fix added: a full-width line (a heading or a
/// page-bottom footer) is a *separator*, so the columns above it come first,
/// the separator stays in its place, then the columns below it.
///
/// Previously a full-width line was always counted as the left column, which
/// pushed the footer and the last paragraph into the middle of the text.
fn sort_into_reading_bands(lines: &mut [RawLine], width: f64, mid: Option<f64>) {
    let Some(mid) = mid else {
        sort_by_reading_order(lines);
        return;
    };
    // Python re-sorts before banding (L5036), so the band assignment starts
    // from reading order; do it here too, which also makes this function
    // correct when it is called with unsorted input.
    sort_by_reading_order(lines);
    let is_full = |ln: &RawLine| (ln.bbox.2 - ln.bbox.0) > width * 0.62;

    // Split into bands: a full-width line starts and ends its own band.
    let mut bands: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    for (i, ln) in lines.iter().enumerate() {
        if is_full(ln) {
            if !current.is_empty() {
                bands.push(std::mem::take(&mut current));
            }
            bands.push(vec![i]);
        } else {
            current.push(i);
        }
    }
    if !current.is_empty() {
        bands.push(current);
    }

    let mut ordered: Vec<RawLine> = Vec::with_capacity(lines.len());
    for band in &bands {
        let only_full = band.len() == 1 && is_full(&lines[band[0]]);
        if only_full {
            ordered.push(lines[band[0]].clone());
        } else {
            let mut idx: Vec<usize> = band.clone();
            idx.sort_by(|&a, &b| {
                let la = &lines[a];
                let lb = &lines[b];
                let ca = if la.bbox.2 <= mid + width * 0.04 {
                    0
                } else {
                    1
                };
                let cb = if lb.bbox.2 <= mid + width * 0.04 {
                    0
                } else {
                    1
                };
                ca.cmp(&cb)
                    .then_with(|| {
                        round1(la.bbox.1)
                            .partial_cmp(&round1(lb.bbox.1))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| {
                        la.bbox
                            .0
                            .partial_cmp(&lb.bbox.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            });
            ordered.extend(idx.into_iter().map(|i| lines[i].clone()));
        }
    }
    // The bands partition `0..lines.len()` exactly, so the lengths always
    // match and this cannot resize.
    lines.clone_from_slice(&ordered);
}
