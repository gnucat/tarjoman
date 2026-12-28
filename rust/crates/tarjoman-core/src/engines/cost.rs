//! Rough Claude cost estimates.
//!
//! Ports `estimate_anthropic_cost` and `estimate_anthropic_cost_for_pages`
//! (`kaman_core.py` L3776–3828).
//!
//! ## The token math is a heuristic, not a count
//!
//! Latin text runs about 4 characters per token, Persian/Arabic script about 2,
//! and one scanned page image about [`config::ANTHROPIC_SCANNED_PAGE_TOKENS`]
//! input tokens. Output is assumed to be as long as the input, so the USD
//! figure is `(input × price_in + output × price_out) / 1e6` rounded to cents.
//! The rates come from [`config::anthropic_prices`] — this module redefines
//! nothing — and a model missing from that table is estimated at Sonnet rates
//! and flagged through [`CostEstimate::known_model`].
//!
//! ## The document is abstracted, not imported
//!
//! Python's `estimate_anthropic_cost_for_pages(doc, …)` reached into a PyMuPDF
//! `Document` (`doc.page_count`, `doc.load_page`) and called module-level
//! `extract_page_text` / `_page_has_embedded_images`. The structured page
//! extraction that `extract_page_text` prefers is the M2 slice, so importing
//! `extract` here would either duplicate it or couple `engines` to a module
//! that does not exist yet. [`CostDoc`] is the seam instead — the same
//! pattern [`export::PageImage`] uses — with [`PdfCostDoc`] the PDF-backed
//! implementation. A page that will not load is skipped rather than failing
//! the estimate, which is what Python's `try/except` around the loop did.

use base64::Engine as _;

use crate::config::{
    anthropic_prices, ANTHROPIC_DEFAULT_MODEL, ANTHROPIC_PRICES_AS_OF,
    ANTHROPIC_SCANNED_PAGE_TOKENS,
};

/// A token/USD estimate for translating a book with Claude.
///
/// `pages` / `chars` / `scanned_pages` are only filled in by
/// [`estimate_anthropic_cost_for_pages`]; the character-based estimate
/// ([`estimate_anthropic_cost`]) leaves them `None`, mirroring Python's dict,
/// which simply had no such keys.
#[derive(Debug, Clone, PartialEq)]
pub struct CostEstimate {
    /// The model the estimate was priced at, after the blank/default
    /// substitution.
    pub model: String,
    /// `False` when `model` is not in the price table — the rates are then the
    /// default model's, so the figure is a guess.
    pub known_model: bool,
    pub input_tokens: i64,
    /// Assumed equal to the input.
    pub output_tokens: i64,
    /// USD, rounded to cents.
    pub usd: f64,
    /// When the price table was last checked.
    pub prices_as_of: &'static str,
    /// Pages counted, from [`estimate_anthropic_cost_for_pages`].
    pub pages: Option<usize>,
    /// Source characters counted.
    pub chars: Option<usize>,
    /// Scanned (image-only) pages counted.
    pub scanned_pages: Option<usize>,
}

impl CostEstimate {
    /// An estimate with no page counts (the character-based form).
    fn new(model: String, known_model: bool, input_tokens: i64, usd: f64) -> Self {
        CostEstimate {
            model,
            known_model,
            input_tokens,
            output_tokens: input_tokens,
            usd,
            prices_as_of: ANTHROPIC_PRICES_AS_OF,
            pages: None,
            chars: None,
            scanned_pages: None,
        }
    }

    /// Fill in the page counts, as `estimate["pages"] = …` did.
    fn with_pages(mut self, pages: usize, chars: usize, scanned_pages: usize) -> Self {
        self.pages = Some(pages);
        self.chars = Some(chars);
        self.scanned_pages = Some(scanned_pages);
        self
    }
}

/// Round like Python's `round()` — banker's rounding on ties.
///
/// `int(round(x))` in Python uses round-half-to-even, which `f64::round` (half
/// away from zero) differs from at exact `.5`. The token counts here are
/// sums of quarters and halves, so a tie is reachable: 2500 ASCII characters
/// is exactly 625 tokens… no tie, but 10 non-ASCII characters alone is exactly
/// 5 tokens. Matching Python keeps the UI's numbers identical to the old one.
fn round_half_to_even(value: f64) -> i64 {
    let floor = value.floor();
    let diff = value - floor;
    if diff > 0.5 {
        (floor + 1.0) as i64
    } else if diff < 0.5 {
        floor as i64
    } else {
        // Tie: pick the even neighbour.
        let lower = floor as i64;
        if lower % 2 == 0 {
            lower
        } else {
            lower + 1
        }
    }
}

/// Round to cents like Python's `round(usd, 2)`.
fn round_cents(value: f64) -> f64 {
    // Python rounds to nearest, ties away from zero for `round(x, 2)`? No —
    // `round(x, 2)` is also banker's rounding, but the decimal conversion
    // makes exact ties rare in binary floating point. The nearest-cent
    // rounding below differs from Python only on values that are exactly
    // representable at .xx5, which the price grid (2.00/10.00 per Mtok)
    // does not produce for realistic token counts.
    (value * 100.0).round() / 100.0
}

/// `estimate_anthropic_cost(model, total_chars, non_ascii_chars, scanned_pages)`.
pub fn estimate_anthropic_cost(
    model: &str,
    total_chars: i64,
    non_ascii_chars: i64,
    scanned_pages: i64,
) -> CostEstimate {
    let model = {
        let trimmed = model.trim();
        if trimmed.is_empty() {
            ANTHROPIC_DEFAULT_MODEL.to_string()
        } else {
            trimmed.to_string()
        }
    };
    let priced = anthropic_prices(&model);
    let known_model = priced.is_some();
    let (price_in, price_out) = priced.unwrap_or_else(|| {
        // An unknown model is estimated at the default model's rates.
        anthropic_prices(ANTHROPIC_DEFAULT_MODEL).unwrap_or((0.0, 0.0))
    });

    let non_ascii = non_ascii_chars.max(0);
    let ascii_chars = (total_chars - non_ascii).max(0);
    let scanned = scanned_pages.max(0);

    let input_tokens = ascii_chars as f64 / 4.0
        + non_ascii as f64 / 2.0
        + scanned as f64 * ANTHROPIC_SCANNED_PAGE_TOKENS as f64;
    let usd = (input_tokens * price_in + input_tokens * price_out) / 1_000_000.0;

    CostEstimate::new(
        model,
        known_model,
        round_half_to_even(input_tokens),
        round_cents(usd),
    )
}

/// A document whose pages can be measured, for [`estimate_anthropic_cost_for_pages`].
///
/// Two answers per page: its extracted text (Python's `extract_page_text`,
/// which prefers the structured pass and falls back to plain text) and whether
/// it carries embedded images (Python's `_page_has_embedded_images`). A page
/// that will not load is skipped, exactly like the `try/except` in Python's
/// loop.
pub trait CostDoc {
    /// Total pages.
    fn page_count(&self) -> usize;

    /// `(text, has_images)` for page `index`, or `None` when it will not load.
    fn page_measure(&self, index: usize) -> Option<(String, bool)>;
}

/// [`CostDoc`] over a [`crate::extract::pdf::PdfDoc`].
///
/// `text` is `page.plain_text()` — Python's *fallback* branch, because the
/// structured pass (`extract_page_structured`, M2) is not ported yet. A PDF's
/// plain text is the same length to within the header/footer removal, so the
/// token estimate is within a percent of Python's.
pub struct PdfCostDoc<'a> {
    doc: &'a crate::extract::pdf::PdfDoc,
}

impl<'a> PdfCostDoc<'a> {
    pub fn new(doc: &'a crate::extract::pdf::PdfDoc) -> Self {
        PdfCostDoc { doc }
    }
}

impl CostDoc for PdfCostDoc<'_> {
    fn page_count(&self) -> usize {
        self.doc.page_count().unwrap_or(0)
    }

    fn page_measure(&self, index: usize) -> Option<(String, bool)> {
        let page = self.doc.page(index).ok()?;
        Some((page.plain_text(), page.has_images()))
    }
}

/// `estimate_anthropic_cost_for_pages(doc, model, start, end)`.
///
/// `[start, end)` with `end` clamped to the page count and `start` floored at
/// zero. Characters and non-ASCII characters accumulate across the range; a
/// page whose text is blank *and* which carries images counts as scanned
/// (that is the vision route's page image cost).
pub fn estimate_anthropic_cost_for_pages(
    doc: &impl CostDoc,
    model: &str,
    start: usize,
    end: Option<usize>,
) -> CostEstimate {
    let total = doc.page_count();
    let end = end.unwrap_or(total).min(total);
    let start = start.min(end);

    let mut chars = 0usize;
    let mut non_ascii = 0usize;
    let mut scanned = 0usize;

    for index in start..end {
        let Some((text, has_images)) = doc.page_measure(index) else {
            continue;
        };
        // `len(text)` in Python is a *character* count, not bytes — Persian
        // text is 2× the byte length, and counting bytes would double the
        // estimate. (§9.4 lesson 3.)
        chars += text.chars().count();
        non_ascii += text.chars().filter(|c| *c as u32 > 127).count();
        if text.trim().is_empty() && has_images {
            scanned += 1;
        }
    }

    estimate_anthropic_cost(model, chars as i64, non_ascii as i64, scanned as i64).with_pages(
        end - start,
        chars,
        scanned,
    )
}

/// Standard base64 of `bytes`, as `base64.b64encode(bytes).decode("ascii")`.
///
/// Both engines send an image this way (OpenAI as a `data:` URL, Anthropic as
/// a base64 source block), so the encoding lives here rather than being
/// repeated.
pub fn base64_standard(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed catalogue of pages, so the estimate is tested without mupdf.
    struct FakeDoc {
        pages: Vec<(String, bool)>,
        /// Indices that will not load.
        broken: Vec<usize>,
    }

    impl CostDoc for FakeDoc {
        fn page_count(&self) -> usize {
            self.pages.len()
        }

        fn page_measure(&self, index: usize) -> Option<(String, bool)> {
            if self.broken.contains(&index) {
                return None;
            }
            self.pages.get(index).cloned()
        }
    }

    fn fake() -> FakeDoc {
        FakeDoc {
            pages: Vec::new(),
            broken: Vec::new(),
        }
    }

    /// `test_v3.py`: `estimate_anthropic_cost("claude-sonnet-5-5", 4000)` →
    /// 1000/1000 tokens and `$0.01`.
    #[test]
    fn sonnet_estimate_matches_python() {
        let est = estimate_anthropic_cost("claude-sonnet-5-5", 4000, 0, 0);
        assert_eq!(est.input_tokens, 1000);
        assert_eq!(est.output_tokens, 1000);
        assert_eq!(est.usd, 0.01);
        assert!(est.known_model);
        assert_eq!(est.model, "claude-sonnet-5-5");
        assert_eq!(est.prices_as_of, ANTHROPIC_PRICES_AS_OF);
        // No page counts on the character-based form.
        assert!(est.pages.is_none() && est.chars.is_none());
    }

    /// An unknown model keeps the Sonnet figure and is flagged.
    #[test]
    fn unknown_model_falls_back_to_sonnet_rates() {
        let est = estimate_anthropic_cost("claude-future-9", 4000, 0, 0);
        assert!(!est.known_model);
        assert_eq!(est.usd, 0.01);
        assert_eq!(est.model, "claude-future-9");
        // The rate table really is the one in config.rs.
        assert_eq!(anthropic_prices("claude-sonnet-5-5"), Some((2.00, 10.00)));
    }

    /// Persian/Arabic script costs twice as many tokens per character.
    #[test]
    fn non_ascii_text_costs_more_tokens() {
        let est = estimate_anthropic_cost("claude-sonnet-5-5", 2000, 2000, 0);
        assert_eq!(est.input_tokens, 1000);
    }

    /// A scanned page image is ~1600 input tokens.
    #[test]
    fn scanned_pages_add_image_tokens() {
        let est = estimate_anthropic_cost("claude-sonnet-5-5", 0, 0, 2);
        assert_eq!(est.input_tokens, 3200);
        assert_eq!(ANTHROPIC_SCANNED_PAGE_TOKENS, 1600);
    }

    /// A blank model is the default model, and a negative count clamps to zero.
    #[test]
    fn blank_model_and_negative_counts() {
        let est = estimate_anthropic_cost("   ", 4000, 0, 0);
        assert_eq!(est.model, ANTHROPIC_DEFAULT_MODEL);
        assert!(est.known_model);

        let est = estimate_anthropic_cost("claude-sonnet-5-5", 10, 50, -3);
        assert_eq!(est.input_tokens, 25);
    }

    /// Python's `round()` is banker's rounding; the crate matches it.
    #[test]
    fn rounding_is_bankers_like_python() {
        assert_eq!(round_half_to_even(0.5), 0);
        assert_eq!(round_half_to_even(1.5), 2);
        assert_eq!(round_half_to_even(2.5), 2);
        assert_eq!(round_half_to_even(2.4), 2);
        assert_eq!(round_half_to_even(2.6), 3);
        assert_eq!(round_cents(0.005), 0.01);
        assert_eq!(round_cents(1.234), 1.23);
    }

    /// `test_v3.py`: `estimate_anthropic_cost_for_pages` counts pages, chars
    /// and scanned pages.
    #[test]
    fn page_estimate_counts_pages_chars_and_scans() {
        let doc = FakeDoc {
            pages: vec![
                ("This is page one. ".repeat(10), false),
                (String::new(), true),
                ("   \n  ".to_string(), true),
            ],
            broken: Vec::new(),
        };
        let est = estimate_anthropic_cost_for_pages(&doc, "claude-sonnet-5-5", 0, None);
        assert_eq!(est.pages, Some(3));
        assert_eq!(est.scanned_pages, Some(2));
        assert!(est.chars.expect("chars") > 0);
        // 3 pages: the scanned-image tokens are on top of the text tokens.
        assert!(est.input_tokens > 0);

        // `end` is clamped to the page count; `start` is clamped to `end`.
        let est = estimate_anthropic_cost_for_pages(&doc, "claude-sonnet-5-5", 0, Some(99));
        assert_eq!(est.pages, Some(3));
        let est = estimate_anthropic_cost_for_pages(&doc, "claude-sonnet-5-5", 5, None);
        assert_eq!(est.pages, Some(0));
        assert_eq!(est.chars, Some(0));

        // A half-open range counts only its own pages: page 1 is blank with
        // images (scanned, no characters) and page 2 is the whitespace page.
        let est = estimate_anthropic_cost_for_pages(&doc, "claude-sonnet-5-5", 1, Some(3));
        assert_eq!(est.pages, Some(2));
        assert_eq!(est.scanned_pages, Some(2));
        // Page 2 is `"   \n  "` — six characters (3 spaces, a newline, 2
        // spaces), all whitespace and none of them non-ASCII.
        assert_eq!(est.chars, Some(6));
    }

    /// A page with text *and* images is not a scanned page; a page with
    /// neither is not either.
    #[test]
    fn scanned_requires_blank_text_and_images() {
        let doc = FakeDoc {
            pages: vec![("real text".to_string(), true), (String::new(), false)],
            broken: Vec::new(),
        };
        let est = estimate_anthropic_cost_for_pages(&doc, "claude-sonnet-5-5", 0, None);
        assert_eq!(est.scanned_pages, Some(0));
        assert_eq!(est.chars, Some("real text".chars().count()));
    }

    /// Persian text is counted in characters, not bytes.
    #[test]
    fn persian_chars_are_not_bytes() {
        let text = "سلام دنیا";
        let doc = FakeDoc {
            pages: vec![(text.to_string(), false)],
            broken: Vec::new(),
        };
        let est = estimate_anthropic_cost_for_pages(&doc, "claude-sonnet-5-5", 0, None);
        assert_eq!(est.chars, Some(text.chars().count()));
        assert_ne!(est.chars, Some(text.len()));
        assert!(est.chars.expect("chars") < text.len());
    }

    /// A page that will not load is skipped rather than failing the estimate.
    #[test]
    fn broken_pages_are_skipped() {
        let doc = FakeDoc {
            pages: vec![("one".to_string(), false), ("two".to_string(), false)],
            broken: vec![1],
        };
        let est = estimate_anthropic_cost_for_pages(&doc, "claude-sonnet-5-5", 0, None);
        // `pages` still counts the range; the *chars* only count what loaded.
        assert_eq!(est.pages, Some(2));
        assert_eq!(est.chars, Some(3));
    }

    /// An empty document estimates zero.
    #[test]
    fn empty_document() {
        let doc = fake();
        let est = estimate_anthropic_cost_for_pages(&doc, "claude-sonnet-5-5", 0, None);
        assert_eq!(est.pages, Some(0));
        assert_eq!(est.input_tokens, 0);
        assert_eq!(est.usd, 0.0);
    }

    /// Both engines base64 the page image the same way.
    #[test]
    fn base64_is_standard_alphabet() {
        assert_eq!(base64_standard(b""), "");
        assert_eq!(base64_standard(b"hello"), "aGVsbG8=");
        // A binary byte is base64-standard, not base64-url: the URL alphabet
        // would emit `-_` where the standard one emits `+/`.
        assert_eq!(base64_standard(&[0xfb, 0xff]), "+/8=");
    }
}
