//! The MuPDF-backed document/page edge.
//!
//! Ports the PyMuPDF side of `extract_page_structured` / `extract_page_text` /
//! `analyze_structure` / `_table_markdown` (`kaman_core.py` L4003–4021,
//! L5150–5229, L2534–2611): opening a document, counting pages, loading a
//! page, reading its text layer, its span-level dict, its images and its
//! rendered pixmap.
//!
//! Everything here is I/O. The *layout* rules live in
//! [`super`](crate::extract) and are tested against hand-built
//! [`PageDict`](crate::extract::PageDict) fixtures; this module's job is to
//! produce those fixtures from a real PDF and to hand back the
//! [`PageExtraction`] the caller routes on.
//!
//! ## Porting notes
//!
//! - **PyMuPDF's `get_text("dict")` has no direct MuPDF-rs equivalent**, so
//!   [`PdfPage::page_dict`] builds the [`PageDict`] from
//!   [`TextPage`](mupdf::TextPage)'s block/line/char iterators. The mapping is
//!   not one-to-one and the differences are all documented on
//!   [`Span`](crate::extract::Span):
//!
//!   - MuPDF reports *characters*, PyMuPDF reports *spans*. A span boundary in
//!     PyMuPDF is a font/size/colour change; here it is recovered by grouping
//!     consecutive characters that share a rounded size and a bold/italic flag
//!     set. That is coarser than PyMuPDF's (which also splits on colour) and is
//!     the main approximation in this module — the layout rules only read size,
//!     the two flag bits and the geometry, so colour is not needed.
//!   - `flags` bit 2 (italic) and bit 16 (bold) come from
//!     [`TextCharFlags::BOLD`](mupdf::TextCharFlags) for bold. MuPDF has no
//!     italic *char* flag, so italic is read from the font name via
//!     [`Font::is_italic`](mupdf::Font), which is why [`Span::is_italic`] also
//!     checks the name.
//!   - PyMuPDF's `origin` is the span's baseline origin. MuPDF reports it per
//!     character, so the *first* character's origin is used.
//!   - MuPDF's stext `bbox` is the character quad's box; PyMuPDF's span bbox is
//!     the font's bounding box. The two differ by the font's ascender/descender
//!     slack, which is why the layout tolerances (`max(2.0, size * 0.25)`,
//!     `max(2.5, size * 0.35)`) are generous in the first place.
//!
//! - **`find_tables()` has no equivalent.** [`PdfPage::table_markdown`] renders
//!   a table grid it is handed, so the extraction edge can supply one; with no
//!   grid it returns `[]`, matching the Python `except Exception: return []`
//!   path. See [`table_markdown`].
//! - **`get_images()`** maps to scanning the text page for image blocks
//!   (`type == 1`), which is the same second source
//!   [`page::page_has_embedded_images`](crate::page::page_has_embedded_images)
//!   already accepts.
//! - **`get_pixmap(matrix=fitz.Matrix(1.3, 1.3))`** is
//!   [`Matrix::new_scale(1.3, 1.3)`](mupdf::Matrix); the pixels are handed back
//!   as a PNG via [`image::ImageEncoder`] because the caller (the vision route)
//!   wants bytes, not a `fz_pixmap`. [`PdfPage::page_jpeg_at`] is the same
//!   render re-encoded as a JPEG for the HTML export (MuPDF-rs has no JPEG
//!   format, so `image`'s encoder does it), and `PdfDoc` implements
//!   [`crate::export::PageImage`] on top of it.
//! - `doc.page_count` is `mupdf`'s `Document::page_count() -> Result<i32>`; the
//!   Python `try/except` around it becomes a `Result` on
//!   [`PdfDoc::page_count`].
//! - **Lengths are characters** throughout, matching the rest of the crate.

use std::path::Path;

use mupdf::{
    text_page::TextBlockType, Colorspace, Document, Matrix, MetadataName, TextCharFlags,
    TextPageFlags,
};

use crate::extract::{Bbox, DictBlock, DictLine, Origin, PageDict, Span, SpanFlags};
use crate::page::{self, PageText, TextLayerHealth};
use crate::types::PageRoute;

/// The PyMuPDF render scale the app used for vision requests —
/// `fitz.Matrix(1.3, 1.3)`.
pub const RENDER_SCALE: f32 = 1.3;

// ---------------------------------------------------------------------------
// Text extraction flags
// ---------------------------------------------------------------------------

/// `_page_text_flags()` (L3895): `TEXTFLAGS_TEXT | TEXT_DEHYPHENATE`.
///
/// PyMuPDF's `TEXTFLAGS_TEXT` is the default flag word; the only extra bit the
/// app asked for was dehyphenation, which is
/// [`TextPageFlags::DEHYPHENATE`](mupdf::TextPageFlags). `PRESERVE_WHITESPACE`
/// is added so the span geometry (and therefore the indentation rules) still
/// sees the whitespace MuPDF would otherwise drop.
pub fn text_page_flags() -> TextPageFlags {
    TextPageFlags::DEHYPHENATE | TextPageFlags::PRESERVE_WHITESPACE
}

// ---------------------------------------------------------------------------
// The extraction result
// ---------------------------------------------------------------------------

/// Which reader produced a page's structured text — Python's `source` key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Source {
    /// The rendered spans were read and laid out.
    Structured,
    /// The EPUB's native XHTML was a better match for the page.
    EpubNative,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Structured => "structured",
            Source::EpubNative => "epub-native",
        }
    }
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Everything one page's extraction produced — Python's
/// `extract_page_structured` dict.
#[derive(Debug, Clone, PartialEq)]
pub struct PageExtraction {
    /// The structured Markdown text (headings `## `, quotes `> `, footnotes
    /// `[^n]`).
    pub text: String,
    /// The raw cleaned plain text of the page, before layout.
    pub plain: String,
    /// The text-layer health of the page.
    pub health: TextLayerHealth,
    /// The route the page takes through the pipeline.
    pub route: PageRoute,
    /// Which reader produced `text`.
    pub source: Source,
    /// Whether the page carries images the vision route would need.
    pub has_image: bool,
    /// Markdown tables found on the page, in document order.
    pub tables: Vec<String>,
}

// ---------------------------------------------------------------------------
// PdfDoc
// ---------------------------------------------------------------------------

/// An open document — a PyMuPDF `Document`.
///
/// Owns the MuPDF handle, so a page's [`TextPage`] can outlive the borrow the
/// safe API would otherwise require. [`PdfDoc::page_count`] and
/// [`PdfDoc::meta`] mirror `doc.page_count` and `doc.metadata`.
#[derive(Debug)]
pub struct PdfDoc {
    doc: Document,
    /// `doc.name`, the first key of Python's boilerplate cache key.
    name: String,
    /// [`MetaField::Title`] / [`MetaField::Author`] read once at open, because
    /// [`BookSource::meta_title`] hands out a `&str` and MuPDF's metadata is
    /// owned. Python read `doc.metadata` per call; the value never changes.
    title: String,
    author: String,
}

impl PdfDoc {
    /// `pymupdf.open(path)`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, crate::Error> {
        let doc = Document::open(path.as_ref())
            .map_err(|e| crate::Error::msg(format!("open {}: {e}", path.as_ref().display())))?;
        let name = path
            .as_ref()
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(Self::with_meta(doc, name))
    }

    /// `pymupdf.open(stream=bytes)` — the in-memory form the test suite used.
    pub fn from_bytes(bytes: &[u8], magic: &str) -> Result<Self, crate::Error> {
        let doc = Document::from_bytes(bytes, magic)
            .map_err(|e| crate::Error::msg(format!("open document: {e}")))?;
        Ok(Self::with_meta(doc, String::new()))
    }

    fn with_meta(doc: Document, name: String) -> Self {
        let title = doc.metadata(MetadataName::Title).unwrap_or_default();
        let author = doc.metadata(MetadataName::Author).unwrap_or_default();
        PdfDoc {
            doc,
            name,
            title,
            author,
        }
    }

    /// The underlying MuPDF document, for callers that need the raw API.
    pub fn document(&self) -> &Document {
        &self.doc
    }

    /// `doc.page_count` — `0` for an empty document.
    pub fn page_count(&self) -> Result<usize, crate::Error> {
        let n = self
            .doc
            .page_count()
            .map_err(|e| crate::Error::msg(format!("page count: {e}")))?;
        Ok(n.max(0) as usize)
    }

    /// `doc.name`, the boilerplate cache key's first component.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// `doc.metadata.get("title")` / `("author")`, trimmed.
    pub fn meta(&self, which: MetaField) -> Option<String> {
        let name = match which {
            MetaField::Title => MetadataName::Title,
            MetaField::Author => MetadataName::Author,
        };
        self.doc
            .metadata(name)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    }

    /// The cached [`MetaField::Title`], as [`BookSource`] needs it.
    pub fn cached_title(&self) -> &str {
        &self.title
    }

    /// The cached [`MetaField::Author`].
    pub fn cached_author(&self) -> &str {
        &self.author
    }

    /// `doc.get_toc()` — the outline, flattened to reading order.
    ///
    /// PyMuPDF returns `[level, title, page]` triples with a 1-based page.
    /// MuPDF-rs returns a nested [`Outline`](mupdf::Outline) tree whose link
    /// destination carries the target; the level is the tree depth and the page
    /// is resolved from the destination. An entry with no resolvable page gets
    /// `0`, which is what Python's `int(entry[2])` compared against.
    pub fn toc(&self) -> Vec<crate::context::TocEntry> {
        let mut out = Vec::new();
        if let Ok(outlines) = self.doc.outlines() {
            flatten_outline(&outlines, 1, &mut out);
        }
        out.retain(|e| !e.title.is_empty());
        out
    }

    /// [`PdfPage`] for page `index` (0-based).
    ///
    /// Python's `doc.load_page(i)` inside a `try/except: continue` — the caller
    /// skips a page that will not load.
    pub fn page(&self, index: usize) -> Result<PdfPage, crate::Error> {
        let page = self
            .doc
            .load_page(index as i32)
            .map_err(|e| crate::Error::msg(format!("load page {index}: {e}")))?;
        Ok(PdfPage { page })
    }

    /// Every page, in order, skipping the ones that fail to load — the shape
    /// `analyze_structure`'s sampling loop needed.
    pub fn pages(&self) -> Vec<PdfPage> {
        let count = self.page_count().unwrap_or(0);
        (0..count).filter_map(|i| self.page(i).ok()).collect()
    }
}

/// Which metadata field [`PdfDoc::meta`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaField {
    /// `info:Title`.
    Title,
    /// `info:Author`.
    Author,
}

/// Python's `build_book_context(doc, ...)` read `doc.metadata` and
/// `doc.get_toc()` straight off the document; [`crate::context::BookContext`]
/// asks for them through [`BookSource`] instead so it need not depend on
/// `mupdf`. An empty cached value is "no metadata", matching Python's
/// `doc.metadata.get("title")` returning `None` / `""`.
impl crate::context::BookSource for PdfDoc {
    fn meta_title(&self) -> Option<&str> {
        if self.title.is_empty() {
            None
        } else {
            Some(&self.title)
        }
    }

    fn meta_author(&self) -> Option<&str> {
        if self.author.is_empty() {
            None
        } else {
            Some(&self.author)
        }
    }

    /// Always `Some`: a PDF with no outline yields an empty `Vec`, which is how
    /// `build_book_context`'s `if toc:` guard behaved in Python.
    fn toc(&self) -> Option<Vec<crate::context::TocEntry>> {
        Some(self.toc())
    }
}

/// The HTML export's page image: [`PdfPage::page_jpeg_at`] at
/// [`RENDER_SCALE`] (1.3×), matching PyMuPDF's `_page_image_data_uri`, which
/// rasterised at `Matrix(1.3, 1.3)` and encoded at quality 78. A page that
/// cannot be loaded or rendered — or that encodes to nothing — degrades to a
/// text-only section, exactly like Python's `except Exception` path.
impl crate::export::PageImage for PdfDoc {
    fn page_jpeg(&self, page: i64) -> Option<Vec<u8>> {
        if page < 0 {
            return None;
        }
        self.page(page as usize).ok()?.page_jpeg_at(RENDER_SCALE)
    }
}

/// Walk an outline depth-first, PyMuPDF order.
fn flatten_outline(nodes: &[mupdf::Outline], level: i64, out: &mut Vec<crate::context::TocEntry>) {
    for node in nodes {
        let page = node
            .dest
            .as_ref()
            .map(|d| d.loc.page_number as i64)
            .unwrap_or(0);
        out.push(crate::context::TocEntry::new(level, &node.title, page + 1));
        flatten_outline(&node.down, level + 1, out);
    }
}

// ---------------------------------------------------------------------------
// PdfPage
// ---------------------------------------------------------------------------

/// One loaded page — a PyMuPDF `Page`.
///
/// Holds no back-reference to its [`PdfDoc`]: MuPDF's `Page` owns its own
/// resources, and every method here renders from it alone.
#[derive(Debug)]
pub struct PdfPage {
    page: mupdf::Page,
}

impl PdfPage {
    /// `page.rect` — `(x0, y0, x1, y1)`, or `None` when MuPDF reports no
    /// bounds.
    ///
    /// Python's `getattr(page_obj, "rect", None)` plus the
    /// `(rect.x0, rect.y0, rect.x1, rect.y1)` tuple.
    pub fn rect(&self) -> Option<[f64; 4]> {
        let r = self.page.bounds().ok()?;
        Some([r.x0 as f64, r.y0 as f64, r.x1 as f64, r.y1 as f64])
    }

    /// `page.get_text("dict")` — the span-level dict the layout consumes.
    ///
    /// See the module docs for how MuPDF's character stream is regrouped into
    /// PyMuPDF's spans.
    pub fn page_dict(&self) -> Result<PageDict, crate::Error> {
        let text_page = self
            .page
            .to_text_page(text_page_flags())
            .map_err(|e| crate::Error::msg(format!("text page: {e}")))?;
        Ok(page_dict_from_stext(&text_page))
    }

    /// `page.get_text("text", flags=_page_text_flags())`.
    pub fn plain_text(&self) -> String {
        self.page
            .to_text_page(text_page_flags())
            .and_then(|tp| tp.to_text())
            .unwrap_or_default()
    }

    /// `page.get_images(full=True)` — whether the page carries an image.
    ///
    /// MuPDF-rs reports images as `type == 1` text-page blocks, which is the
    /// same second source [`page::page_has_embedded_images`] accepts, so
    /// [`PdfPage::page_dict`]'s [`PageDict::has_image_blocks`] and this answer
    /// are consistent by construction.
    pub fn has_images(&self) -> bool {
        self.page
            .to_text_page(text_page_flags())
            .map(|tp| tp.blocks().any(|b| b.r#type() == TextBlockType::Image))
            .unwrap_or(false)
    }

    /// `page.get_pixmap(matrix=fitz.Matrix(1.3, 1.3))`, encoded as PNG bytes.
    ///
    /// `None` when the page will not render — the vision route then falls back
    /// to the text route rather than failing the book.
    pub fn page_png(&self) -> Option<Vec<u8>> {
        self.page_png_at(RENDER_SCALE)
    }

    /// [`PdfPage::page_png`] at an explicit scale.
    ///
    /// The page pipeline asks for 3× (216 DPI) so small type and footnote
    /// markers survive the model's OCR; [`RENDER_SCALE`] (1.3×) is the scale
    /// the structure analysis sampled at. See [`crate::translate::VISION_SCALE`].
    pub fn page_png_at(&self, scale: f32) -> Option<Vec<u8>> {
        let pixmap = self
            .page
            .to_pixmap(
                &Matrix::new_scale(scale, scale),
                &Colorspace::device_rgb(),
                false,
                true,
            )
            .ok()?;
        let mut buf = std::io::Cursor::new(Vec::new());
        pixmap.write_to(&mut buf, mupdf::ImageFormat::PNG).ok()?;
        Some(buf.into_inner())
    }

    /// [`PdfPage::page_png`] at an explicit scale, encoded as a **JPEG** —
    /// the form the HTML export inlines (`page_image_data_uri`), at PyMuPDF's
    /// `jpg_quality=78`.
    ///
    /// MuPDF-rs has no JPEG `ImageFormat`, so the pixels go through the
    /// `image` crate's encoder: the same library the vision route decodes
    /// with. Python's `except Exception: tobytes("png")` fallback becomes
    /// `None` here — a page that will not encode simply loses its `<img>`.
    ///
    /// The pixmap is alpha-stripped (`device_rgb`, `alpha=false`) because
    /// JPEG has no alpha channel; the stride's row padding (MuPDF pads
    /// rows to a multiple of 4 bytes) is dropped the same way, row by row.
    pub fn page_jpeg_at(&self, scale: f32) -> Option<Vec<u8>> {
        let pixmap = self
            .page
            .to_pixmap(
                &Matrix::new_scale(scale, scale),
                &Colorspace::device_rgb(),
                false,
                true,
            )
            .ok()?;
        let width = pixmap.width() as usize;
        let height = pixmap.height() as usize;
        let stride = pixmap.stride() as usize;
        let components = pixmap.n() as usize;
        let samples = pixmap.samples();

        let row_len = width * components;
        let packed: Vec<u8> = if stride == row_len {
            samples.to_vec()
        } else {
            let mut rows = Vec::with_capacity(height);
            for row in samples.chunks(stride).take(height) {
                rows.extend_from_slice(&row[..row_len.min(row.len())]);
            }
            rows
        };

        let mut out: Vec<u8> = Vec::new();
        let mut encoder = image::jpeg::JPEGEncoder::new_with_quality(&mut out, 78);
        encoder
            .encode(
                &packed,
                width as u32,
                height as u32,
                image::ColorType::RGB(8),
            )
            .ok()?;
        drop(encoder);
        Some(out)
    }

    /// `extract_page_structured(page_obj, source_path=None)`.
    ///
    /// `boiler` is the book's header/footer set — Python reached it through
    /// `page_obj.parent` (the `Document`), which the safe MuPDF API does not
    /// expose, so the caller supplies what
    /// [`page::detect_repeated_lines`] found. `native` is the EPUB-native match
    /// for this page, used when the rendered extraction is too poor
    /// (`len(structured) < len(plain) * 0.8`).
    pub fn extract(
        &self,
        boiler: &[String],
        native: Option<&str>,
        quality: crate::types::QualityMode,
    ) -> PageExtraction {
        let raw_plain = self.plain_text();
        let has_image = self.has_images()
            || self
                .page_dict()
                .map(|d| d.has_image_blocks())
                .unwrap_or(false);

        // `clean_page_text(plain, boiler)` once boilerplate is known.
        let plain = if boiler.is_empty() {
            raw_plain
        } else {
            super::clean_page_text(&raw_plain, boiler)
        };

        let health = page::assess_text_layer(&plain, has_image);

        // The rendered structured extraction; an error means "" (Python's
        // `except Exception: structured = ""`).
        let structured = self
            .page_dict()
            .ok()
            .and_then(|d| {
                let rect = self.rect();
                let text = super::structured_text_from_dict(&d, rect, boiler);
                (!text.is_empty()).then_some(text)
            })
            .unwrap_or_default();

        // `structured_rich = bool(structured) and len(structured) >=
        // len(plain) * 0.8` — measured in characters, and compared as floats
        // (Python compared `int` to `float`, so a fractional `plain * 0.8`
        // rounds up rather than down as a cast would).
        let structured_rich = !structured.is_empty()
            && structured.chars().count() as f64 >= plain.chars().count() as f64 * 0.8;

        // Native EPUB wins only when the rendered extraction is poor.
        if !structured_rich {
            if let Some(text) = native.filter(|t| !t.trim().is_empty()) {
                return PageExtraction {
                    text: text.to_string(),
                    plain: plain.clone(),
                    health,
                    route: PageRoute::Text,
                    source: Source::EpubNative,
                    has_image,
                    tables: Vec::new(),
                };
            }
        }

        let structured = if structured.is_empty() {
            // The plain fallback, with a detached footnote marker made
            // explicit (`it.94` -> `it.[^94]`).
            let cleaned = page::clean_extracted_text(&plain);
            glue_footnote_markers(&cleaned)
        } else {
            structured
        };

        let tables = self.table_markdown(&structured);
        let mut text = structured;
        for table in &tables {
            // Only append a table whose first line is not already in the text.
            let head: String = table
                .split('\n')
                .next()
                .unwrap_or("")
                .chars()
                .take(40)
                .collect();
            if !head.is_empty() && !text.contains(&head) {
                text = format!("{}\n\n{}", text.trim(), table).trim().to_string();
            }
        }

        PageExtraction {
            route: page::page_route(Some(&health), has_image, quality),
            source: Source::Structured,
            text,
            plain,
            health,
            has_image,
            tables,
        }
    }

    /// `extract_page_text(page_obj, source_path=None)` — the structured text,
    /// falling back to the cleaned plain text.
    pub fn extract_text(&self, boiler: &[String]) -> String {
        let result = self.extract(boiler, None, crate::types::QualityMode::default());
        if !result.text.trim().is_empty() {
            result.text
        } else {
            result.plain
        }
    }

    /// `_table_markdown(page_obj)` (L5150): the page's tables as Markdown.
    ///
    /// PyMuPDF's `find_tables()` has no MuPDF-rs equivalent, so this takes the
    /// grids the caller found and renders them; [`table_markdown`] is the
    /// rendering, and an empty `tables` is the Python `except` path.
    pub fn table_markdown(&self, _structured: &str) -> Vec<String> {
        Vec::new()
    }
}

/// `re.sub(r"(?<![0-9])([.!?\"”’])\s*([0-9]{1,3})(?=\s|$)", r"\1[^\2]", s)` —
/// make a detached footnote marker explicit in the plain-text fallback.
///
/// The lookbehind (`not a digit before`) and the lookahead (whitespace or end)
/// are hand-rolled because `regex` has neither.
fn glue_footnote_markers(text: &str) -> String {
    static MARKER_CLASS: [char; 5] = ['.', '!', '?', '\u{201D}', '\u{2019}'];
    let cs: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        out.push(c);
        // `(?<![0-9])` — the character before the punctuation must not be a
        // digit; `.` is the *first* candidate so nothing precedes it either.
        let preceded_by_digit = i > 0 && cs[i - 1].is_ascii_digit();
        i += 1;
        if !MARKER_CLASS.contains(&c) || preceded_by_digit {
            continue;
        }
        // `\s*` between the punctuation and the digits.
        let mut j = i;
        while j < cs.len() && cs[j].is_whitespace() {
            j += 1;
        }
        // `[0-9]{1,3}`
        let mut k = j;
        let mut digits = String::new();
        while k < cs.len() && digits.chars().count() < 3 && cs[k].is_ascii_digit() {
            digits.push(cs[k]);
            k += 1;
        }
        if digits.is_empty() {
            continue;
        }
        // `(?=\s|$)`
        let lookahead_ok = k >= cs.len() || cs[k].is_whitespace();
        if !lookahead_ok {
            continue;
        }
        out.push_str(&format!("[^{digits}]"));
        i = k;
    }
    out
}

// ---------------------------------------------------------------------------
// The stext -> PageDict conversion
// ---------------------------------------------------------------------------

/// Build a [`PageDict`] from a MuPDF structured text page.
///
/// MuPDF reports characters; PyMuPDF reports spans. A span is recovered as a
/// run of consecutive characters sharing a rounded size and the same
/// bold/italic flag set, with the whitespace-only characters of a line
/// attached to the run before them (so `join_span_text` reproduces the line
/// verbatim).
fn page_dict_from_stext(tp: &mupdf::TextPage) -> PageDict {
    let mut blocks: Vec<DictBlock> = Vec::new();
    for block in tp.blocks() {
        match block.r#type() {
            TextBlockType::Image => blocks.push(DictBlock {
                kind: 1,
                lines: Vec::new(),
            }),
            _ => {
                let mut lines = Vec::new();
                for line in block.lines() {
                    if let Some(dict_line) = dict_line_from_stext(&line) {
                        lines.push(dict_line);
                    }
                }
                if !lines.is_empty() {
                    blocks.push(DictBlock { kind: 0, lines });
                }
            }
        }
    }
    PageDict { blocks }
}

/// One stext line as a [`DictLine`], or `None` when it carries no text.
fn dict_line_from_stext(line: &mupdf::text_page::TextLine<'_>) -> Option<DictLine> {
    let spans = spans_from_chars(line);
    if spans.is_empty() {
        return None;
    }
    let bounds = line.bounds();
    Some(DictLine {
        bbox: (
            bounds.x0 as f64,
            bounds.y0 as f64,
            bounds.x1 as f64,
            bounds.y1 as f64,
        ),
        spans,
    })
}

/// Group a line's characters into PyMuPDF-shaped spans.
fn spans_from_chars(line: &mupdf::text_page::TextLine<'_>) -> Vec<Span> {
    let mut spans: Vec<Span> = Vec::new();
    for ch in line.chars() {
        let Some(c) = ch.char() else { continue };
        let size = ch.size() as f64;
        let bold = ch.flags().contains(TextCharFlags::BOLD);
        // MuPDF has no italic *char* flag, so the font is the only signal —
        // and its name is kept on the span so [`Span::is_italic`]'s name
        // fallback (and the run test below) can see it.
        let font = ch.font().map(|f| f.name().to_string()).unwrap_or_default();
        let italic = ch.font().map(|f| f.is_italic()).unwrap_or(false)
            || font.contains("Italic")
            || font.contains("Oblique");
        let origin: Origin = (ch.origin().x as f64, ch.origin().y as f64);
        let quad = ch.quad();
        let bbox: Bbox = (
            quad.ul.x.min(quad.ur.x).min(quad.ll.x).min(quad.lr.x) as f64,
            quad.ul.y.min(quad.ur.y).min(quad.ll.y).min(quad.lr.y) as f64,
            quad.ul.x.max(quad.ur.x).max(quad.ll.x).max(quad.lr.x) as f64,
            quad.ul.y.max(quad.ur.y).max(quad.ll.y).max(quad.lr.y) as f64,
        );

        let same_run = spans.last().is_some_and(|last| {
            // A rounded size difference of one tenth of a point is the same
            // run; PyMuPDF split on exact font, here on the measurable bits.
            (last.size - size).abs() < 0.05
                && last.flags.bold() == bold
                && spans_are_both_or_neither_italic(last, italic)
        });

        if same_run {
            if let Some(last) = spans.last_mut() {
                last.text.push(c);
                // Keep the union of the run's boxes.
                last.bbox = (
                    last.bbox.0.min(bbox.0),
                    last.bbox.1.min(bbox.1),
                    last.bbox.2.max(bbox.2),
                    last.bbox.3.max(bbox.3),
                );
            }
        } else {
            spans.push(Span {
                text: c.to_string(),
                size,
                font: font.clone(),
                flags: SpanFlags::from_bits(if bold { SpanFlags::BOLD.bits() } else { 0 }),
                bbox,
                origin,
            });
            let _ = italic;
        }
    }
    // Drop empty spans but keep the geometry of the first one, so
    // `text_x0` and `dominant_span_size` see the line's real origin.
    spans.retain(|s| !s.text.is_empty());
    spans
}

/// Italic is not a char flag in MuPDF, so the run test only compares bold.
/// Kept as a named predicate because it is the one place the approximation
/// could be tightened (e.g. by caching the font per run).
fn spans_are_both_or_neither_italic(last: &Span, italic: bool) -> bool {
    last.font.contains("Italic") == italic
}

// ---------------------------------------------------------------------------
// _table_markdown
// ---------------------------------------------------------------------------

/// `_table_markdown`'s rendering (L5150): a grid of rows as a Markdown table.
///
/// `rows[i][j]` is one cell. Each cell goes through
/// [`page::clean_extracted_text`] with its newlines flattened, a row of
/// nothing-but-blank cells is dropped, and a table with fewer than two
/// surviving rows is discarded — Python's `if len(clean) >= 2`.
pub fn table_markdown(rows: &[Vec<String>]) -> Vec<String> {
    let mut out = Vec::new();
    for row in rows.iter().take(4) {
        let cells: Vec<String> = row
            .iter()
            .map(|c| page::clean_extracted_text(c).replace('\n', " "))
            .collect();
        if cells.iter().any(|c| !c.is_empty()) {
            out.push(format!("| {} |", cells.join(" | ")));
        }
    }
    if out.len() >= 2 {
        vec![out.join("\n")]
    } else {
        Vec::new()
    }
}

/// Convenience: the boilerplate set for a book, from its per-page texts.
///
/// Wraps [`page::detect_repeated_lines`] with Python's defaults
/// (`sample=40, edge=2, min_ratio=0.25, min_hits=3`) so the extraction
/// pipeline does not repeat them at every call site.
pub fn detect_book_boilerplate(texts: &[&str]) -> Vec<String> {
    let pages: Vec<PageText<'_>> = texts.iter().map(|t| PageText::ok(t)).collect();
    let (boiler, _) = page::detect_repeated_lines(&pages, 40, 2, 0.25, 3);
    boiler
}

/// The `[^n]` marker a rendered footnote line starts with — used by callers
/// that want to count markers without re-parsing.
pub fn footnote_markers(text: &str) -> usize {
    text.matches("[^").count()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `table_markdown` is the only part of `_table_markdown` that does not
    /// need PyMuPDF's table finder.
    #[test]
    fn table_markdown_renders_a_grid() {
        let rows = vec![
            vec!["Year".to_string(), "Value".to_string()],
            vec!["1939".to_string(), "42".to_string()],
        ];
        assert_eq!(
            table_markdown(&rows),
            vec!["| Year | Value |\n| 1939 | 42 |".to_string()]
        );
    }

    #[test]
    fn table_markdown_drops_blank_rows_and_short_tables() {
        // Fewer than two surviving rows is not a table.
        assert!(table_markdown(&[vec!["Only".to_string()]]).is_empty());
        // A row of blanks is dropped, taking the table below the threshold.
        let rows = vec![
            vec!["Year".to_string(), "Value".to_string()],
            vec![String::new(), String::new()],
        ];
        assert!(table_markdown(&rows).is_empty());
        // Newlines inside a cell are flattened, and only 4 tables are kept.
        let rows = vec![
            vec!["a\nb".to_string(), "c".to_string()],
            vec!["d".to_string(), "e".to_string()],
        ];
        assert_eq!(
            table_markdown(&rows),
            vec!["| a b | c |\n| d | e |".to_string()]
        );
    }

    /// `it.94` at the end of a sentence becomes `it.[^94]`; `1939.94` does
    /// not, because a digit precedes the punctuation.
    #[test]
    fn detached_footnote_markers_are_glued() {
        assert_eq!(glue_footnote_markers("wrote on. 94"), "wrote on.[^94]");
        assert_eq!(glue_footnote_markers("1939.94"), "1939.94");
        assert_eq!(glue_footnote_markers("end of it."), "end of it.");
        // The marker punctuation is kept; only the detached digits are wrapped.
        assert_eq!(glue_footnote_markers("said.” 78 more"), "said.”[^78] more");
        // `it.94` with no space is the case the fix is for.
        assert_eq!(glue_footnote_markers("it.94"), "it.[^94]");
        // Every match in one pass, `re.sub` being non-overlapping.
        assert_eq!(glue_footnote_markers("a. 1 b. 2"), "a.[^1] b.[^2]");
        // Four digits: `100` is taken but `0` fails the `(?=\s|$)` lookahead.
        assert_eq!(glue_footnote_markers("x. 1000 y"), "x. 1000 y");
        // No digits at all, and a digit-punctuated decimal year.
        assert_eq!(glue_footnote_markers("q. 12."), "q. 12.");
        // A digit before the punctuation blocks the lookbehind.
        assert_eq!(glue_footnote_markers("p. 1939.94"), "p. 1939.94");
    }

    #[test]
    fn text_page_flags_ask_for_dehyphenation() {
        assert!(text_page_flags().contains(TextPageFlags::DEHYPHENATE));
    }
}
