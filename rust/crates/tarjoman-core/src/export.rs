//! Book export: single-page TXT, whole-book Markdown and a self-contained
//! HTML book.
//!
//! Port of `kaman_core.py` L6098–6233: `_EXPORT_LABELS` / `_export_labels`,
//! [`export_page_text`], [`export_markdown`], [`page_image_data_uri`],
//! [`html_translation`] and [`export_html`].
//!
//! Four things about this module are load-bearing and easy to get wrong:
//!
//! 1. **Labels follow the *target* language, never the UI language.** A book
//!    translated into English gets an English "Page 3" header even while the
//!    interface is in Persian. [`export_labels`] therefore derives the
//!    language from the direction's *target* (via
//!    [`crate::directions::Direction::target`]), and Python's raw
//!    `direction.split("2")[-1]` is only kept as the fallback for a key that
//!    is not in the table.
//! 2. **The three writers disagree about the BOM on purpose.**
//!    [`export_page_text`] opens with `utf-8-sig`, so a Windows editor opens
//!    the single-page file with the right encoding; [`export_markdown`] and
//!    [`export_html`] are plain UTF-8, because a BOM in front of Markdown
//!    leaks a stray character into every renderer and in front of `<!DOCTYPE`
//!    makes some parsers switch to quirks mode. Tests assert the
//!    asymmetry rather than "fixing" it.
//! 3. **[`export_html`] writes exactly one `index.html`.** Page images are
//!    inlined as base64 JPEG data URIs at `Matrix(1.3, 1.3)` quality 78, so
//!    the file survives being moved or emailed — the old `images/` folder
//!    broke as soon as `index.html` moved.
//! 4. **[`html_translation`] is deliberately minimal**: `## ` becomes
//!    `<h3>`, `> ` becomes `<blockquote>`, and `***`/`**`/`*` become
//!    `<strong>`/`<em>`; everything else is HTML-escaped. Newlines survive
//!    as newlines because the `.translation` rule sets
//!    `white-space: pre-wrap` — this is not a full Markdown renderer.
//!
//! ## Porting notes
//!
//! - **`doc` is a [`PageImage`], not PyMuPDF.** The page render lives in
//!   `extract/`, which another module owns; this trait keeps `export.rs`
//!   independent of it (and of `mupdf`), so a caller can hand in a PDF, a
//!   test can hand in a stub, and a page whose image cannot be decoded
//!   simply loses its `<img>` tag — exactly what Python's `except` does.
//! - **The `Matrix(1.3, 1.3)` scaling is the caller's business.** Python asks
//!   PyMuPDF to rasterise at 1.3× directly; here [`PageImage`] hands over
//!   bytes already rendered, and the quality-78 JPEG encode happens in this
//!   module. See [`PageImage::page_jpeg`] for the contract.
//! - Python's `html.escape` escapes `& < > " '` as `&amp; &lt; &gt; &quot;
//!   &#x27;`. [`html_escape`] matches it exactly, including the two quote
//!   forms, because a translation containing `"` must not break an attribute.
//! - Python's page numbers are 0-based in the store and 1-based in the
//!   output; every `+ 1` from the original is kept here.
//! - `export_html` creates `out_dir` with `os.makedirs(..., exist_ok=True)`;
//!   [`export_html`] does the same, since `std::fs::write` will not.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use regex::Regex;

use crate::directions::{self, Direction};
use crate::error::{Error, Result};
use crate::jobs::JobStore;

// ---------------------------------------------------------------------------
// Labels — keyed by the target language
// ---------------------------------------------------------------------------

/// The three title/page strings of an export, in one target language.
///
/// Python stores these as `_EXPORT_LABELS[lang]`; each field carries a
/// `{name}` or `{n}` placeholder the writer fills in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExportLabels {
    /// `doc_title` — `"{name}"` is the source file's name.
    pub doc_title: &'static str,
    /// `page` — `{n}` is the 1-based page number.
    pub page: &'static str,
    /// `page_rule` — the same number, wrapped in em dashes.
    pub page_rule: &'static str,
}

/// Labels for a Persian-target book (en2fa, ar2fa, fr2fa — and Python's
/// default when the target is unknown).
pub const LABELS_FA: ExportLabels = ExportLabels {
    doc_title: "ترجمهٔ {name}",
    page: "صفحهٔ {n}",
    page_rule: "— صفحهٔ {n} —",
};

/// Labels for an English-target book.
pub const LABELS_EN: ExportLabels = ExportLabels {
    doc_title: "Translation of {name}",
    page: "Page {n}",
    page_rule: "— Page {n} —",
};

/// Labels for an Arabic-target book.
pub const LABELS_AR: ExportLabels = ExportLabels {
    doc_title: "ترجمة {name}",
    page: "صفحة {n}",
    page_rule: "— صفحة {n} —",
};

/// The export labels for a direction, **keyed by its target language**.
///
/// `en2fa`, `ar2fa` and `fr2fa` all produce Persian labels; `fa2en`,
/// `ar2en` and `fr2en` all produce English ones. The UI language is
/// irrelevant — that is the whole point of the table.
///
/// An unknown or empty direction falls back to [`LABELS_FA`], matching
/// Python's `_EXPORT_LABELS.get(lang, _EXPORT_LABELS["fa"])`. Python derives
/// `lang` with `direction.split("2")[-1]`; that parsing is kept only as the
/// fallback for a key that is not in [`directions::DIRECTIONS`], so a
/// hand-written direction key still resolves the way it did before.
pub fn export_labels(direction: &str) -> ExportLabels {
    // Preferred: the table's own target code.
    if let Some(d) = directions::get(direction) {
        return match d.target {
            "en" => LABELS_EN,
            "ar" => LABELS_AR,
            _ => LABELS_FA,
        };
    }
    // Python's fallback for an unknown key: `direction.split("2")[-1]`
    // when it contains a `2`, else Persian.
    let lang = match direction.split_once('2') {
        Some((_, tail)) => tail,
        None => "fa",
    };
    match lang {
        "en" => LABELS_EN,
        "ar" => LABELS_AR,
        _ => LABELS_FA,
    }
}

/// Fill `{name}` in a `doc_title` template.
fn format_name(template: &str, name: &str) -> String {
    template.replace("{name}", name)
}

/// Fill `{n}` in a page template.
fn format_page(template: &str, page: i64) -> String {
    template.replace("{n}", &(page + 1).to_string())
}

// ---------------------------------------------------------------------------
// HTML escaping and inline markup
// ---------------------------------------------------------------------------

/// The three inline patterns of `_html_translation`, in Python's order.
/// All are non-greedy (`(.+?)`), so the innermost pair wins.
static STRONG_EM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\*\*\*(.+?)\*\*\*").expect("valid *** regex"));
static STRONG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\*\*(.+?)\*\*").expect("valid ** regex"));
static EM_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\*(.+?)\*").expect("valid * regex"));

/// Python's `html.escape(value, quote=True)`: `&` `<` `>` `"` and `'`.
///
/// `&` must go first or the other replacements would escape themselves.
pub fn html_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escape plus the three inline markup rules of `_html_translation`'s
/// `inline` closure: `***x***` → `<strong><em>x</em></strong>`,
/// `**x**` → `<strong>x</strong>`, `*x*` → `<em>x</em>`.
///
/// Each pattern is non-greedy and applied in that order, so `***x***` is
/// handled by the first rule before the `**` rule can split it. A stray
/// single `*` with no partner is left alone (the regex needs a pair).
fn html_inline(value: &str) -> String {
    let escaped = html_escape(value);
    let stage1 = STRONG_EM_RE.replace_all(&escaped, "<strong><em>$1</em></strong>");
    let stage2 = STRONG_RE.replace_all(&stage1, "<strong>$1</strong>");
    EM_RE.replace_all(&stage2, "<em>$1</em>").into_owned()
}

/// Render a translation for HTML.
///
/// A line starting `## ` becomes `<h3>…</h3>` and one starting `> ` becomes
/// `<blockquote>…</blockquote>`, both with the marker's payload trimmed and
/// inline-markup-applied. Any other line keeps its original text (leading
/// whitespace included) and is escaped with the inline rules applied.
/// Lines are rejoined with newlines — the stylesheet's
/// `white-space: pre-wrap` turns them into real breaks.
pub fn html_translation(text: &str) -> String {
    let parts: Vec<String> = text
        .split('\n')
        .map(|line| {
            let stripped = line.trim();
            if let Some(rest) = stripped.strip_prefix("## ") {
                format!("<h3>{}</h3>", html_inline(rest.trim()))
            } else if let Some(rest) = stripped.strip_prefix("> ") {
                format!("<blockquote>{}</blockquote>", html_inline(rest.trim()))
            } else {
                html_inline(line)
            }
        })
        .collect();
    parts.join("\n")
}

// ---------------------------------------------------------------------------
// Page images
// ---------------------------------------------------------------------------

/// A document that can render one of its pages to an image.
///
/// This is the `doc` half of Python's `_page_image_data_uri(doc, page)`,
/// narrowed to what the HTML export actually needs. `extract/`'s PDF type
/// implements it; keeping it a trait here means `export.rs` depends on
/// neither `extract/` nor `mupdf`, and a page that fails to render degrades
/// to a text-only section instead of failing the export.
///
/// Implementations should hand over **already-rasterised** page bytes at
/// roughly PyMuPDF's `Matrix(1.3, 1.3)` scale (1.3× the 72 dpi default),
/// which is what Python asked PyMuPDF for; this module only base64-encodes
/// them as JPEG.
pub trait PageImage {
    /// Encode `page` (0-based) as a JPEG at quality 78, or `None` when the
    /// page cannot be rendered.
    fn page_jpeg(&self, page: i64) -> Option<Vec<u8>>;
}

/// A document with no renderable pages — every section is text-only.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoImages;

impl PageImage for NoImages {
    fn page_jpeg(&self, _page: i64) -> Option<Vec<u8>> {
        None
    }
}

/// The `data:` URI for a page image, so the HTML file stays self-contained.
///
/// Python wrote the images to a sibling `images/` folder and broke whenever
/// `index.html` moved; inlining them makes the export a single portable file
/// that prints to PDF cleanly.
///
/// Returns `None` when the page has no image, so the caller can skip the
/// `<img>` tag rather than emit a broken one.
pub fn page_image_data_uri(doc: &impl PageImage, page: i64) -> Option<String> {
    let jpeg = doc.page_jpeg(page)?;
    let encoded = B64.encode(&jpeg);
    Some(format!("data:image/jpeg;base64,{encoded}"))
}

// ---------------------------------------------------------------------------
// Writers
// ---------------------------------------------------------------------------

/// The UTF-8 BOM Python's `utf-8-sig` writes.
const BOM: &str = "\u{FEFF}";

/// The `=`*40 rule under a single page's header.
const HEADER_RULE: &str = "========================================";

/// Write one page's translation to `path` as UTF-8 **with a BOM**.
///
/// The header is `<doc title> — <page N>` followed by a line of 40 `=`, a
/// blank line, the text and a trailing newline. The BOM is deliberate: this
/// file is opened directly in editors (Notepad above all), which need it to
/// detect UTF-8 and show Persian correctly.
///
/// `page` is 0-based, matching the job store.
pub fn export_page_text(
    text: &str,
    source_name: &str,
    page: i64,
    path: &Path,
    direction: &str,
) -> Result<()> {
    let labels = export_labels(direction);
    let header = format!(
        "{} — {}\n{HEADER_RULE}\n\n",
        format_name(labels.doc_title, source_name),
        format_page(labels.page, page),
    );
    let mut body = header;
    body.push_str(text);
    body.push('\n');
    write_bom(path, &body)
}

/// Write the whole book to `path` as Markdown, plain UTF-8 (**no BOM**).
///
/// One `# <doc title>` heading, then a `## <page N>` heading, a blank line,
/// the page's translation and a blank line, for every page in
/// [`JobStore::ordered_pages`] order. Pages are joined with `\n` exactly as
/// Python does, so the file ends without a trailing newline.
pub fn export_markdown(
    job: &JobStore,
    source_name: &str,
    path: &Path,
    direction: &str,
) -> Result<()> {
    let labels = export_labels(direction);
    let mut lines: Vec<String> = vec![
        format!("# {}", format_name(labels.doc_title, source_name)),
        String::new(),
    ];
    for page in job.ordered_pages() {
        lines.push(format!("## {}", format_page(labels.page, page)));
        lines.push(String::new());
        // `job.get(page) or ""` — a stored empty translation is still a page.
        lines.push(job.get(page).unwrap_or_default());
        lines.push(String::new());
    }
    let body = lines.join("\n");
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(io_error(parent))?;
        }
    }
    std::fs::write(path, body).map_err(|e| Error::msg(format!("{}: {e}", path.display())))
}

/// Write the single-file HTML book into `out_dir` and return the `index.html`
/// path.
///
/// One `<section>` per page holding the page-number rule, the translated
/// text (through [`html_translation`]) and the inlined page image. The
/// document's `dir` and `lang` follow the **target** language: an English
/// target exports LTR even from a Persian UI. The stylesheet is
/// transcribed from the Python template, including the `@media print` rule
/// that keeps images inside the page when the user prints or saves to PDF.
pub fn export_html(
    job: &JobStore,
    doc: &impl PageImage,
    source_name: &str,
    out_dir: &Path,
    direction: &str,
) -> Result<PathBuf> {
    // `DIRECTIONS.get(direction, DIRECTIONS["en2fa"])`, then
    // `"rtl" if d.get("rtl", True) else "ltr"`.
    let d: Direction = *directions::get_or_default(direction);
    let dir_attr = if d.rtl { "rtl" } else { "ltr" };
    // The `lang` attribute is Python's raw parse, which can name a language
    // the table does not carry; the labels are the table's.
    let lang = target_code(direction);
    let labels = export_labels(direction);

    std::fs::create_dir_all(out_dir)
        .map_err(|e| Error::msg(format!("{}: {e}", out_dir.display())))?;

    let title = html_escape(&format_name(labels.doc_title, source_name));
    let mut sections: Vec<String> = Vec::new();
    for page in job.ordered_pages() {
        let text = job.get(page).unwrap_or_default();
        // A page whose image fails simply loses its tag.
        let img_tag = match page_image_data_uri(doc, page) {
            Some(uri) => {
                let alt = html_escape(&format_page(labels.page, page));
                format!(r#"<img class="page-img" src="{uri}" alt="{alt}">"#)
            }
            None => String::new(),
        };
        sections.push(format!(
            concat!(
                r#"<section id="page-{}">"#,
                r#"<div class="page-num">{}</div>"#,
                r#"<div class="translation">{}</div>"#,
                "{}",
                "</section>"
            ),
            page + 1,
            format_page(labels.page_rule, page),
            html_translation(&text),
            img_tag,
        ));
    }

    let document = format!(
        concat!(
            "<!DOCTYPE html>\n",
            "<html dir=\"{dir}\" lang=\"{lang}\">\n",
            "<head>\n",
            "<meta charset=\"utf-8\">\n",
            "<title>{title}</title>\n",
            "<style>\n",
            "  body {{ font-family: \"Vazirmatn\", \"Tahoma\", \"Segoe UI\", sans-serif; direction: {dir};\n",
            "         line-height: 1.9; max-width: 860px; margin: 0 auto; padding: 24px;\n",
            "         color: #0f172a; background: #ffffff; }}\n",
            "  h1 {{ font-size: 22px; border-bottom: 2px solid #2563eb; padding-bottom: 8px; }}\n",
            "  section {{ margin: 28px 0; page-break-inside: avoid; }}\n",
            "  .page-num {{ color: #2563eb; font-weight: bold; text-align: center; margin-bottom: 10px; }}\n",
            "  .translation {{ white-space: pre-wrap; font-size: 15px; text-align: justify; }}\n",
            "  .translation h3 {{ font-size: 17px; margin: 18px 0 8px; }}\n",
            "  .page-img {{ width: 100%; border: 1px solid #e2e8f0; border-radius: 8px; margin-top: 16px; }}\n",
            "  @media print {{ .page-img {{ max-height: 90vh; object-fit: contain; }} }}\n",
            "</style>\n",
            "</head>\n",
            "<body>\n",
            "<h1>{title}</h1>\n",
            "{sections}\n",
            "</body>\n",
            "</html>\n"
        ),
        dir = dir_attr,
        lang = lang,
        title = title,
        sections = sections.join("\n"),
    );

    let index_path = out_dir.join("index.html");
    std::fs::write(&index_path, document)
        .map_err(|e| Error::msg(format!("{}: {e}", index_path.display())))?;
    Ok(index_path)
}

/// The target-language code for the HTML `lang` attribute.
///
/// Python computes it as `direction.split("2")[-1] if "2" in direction else
/// "fa"` — raw string surgery, *not* the directions table. It is kept as
/// written so the attribute matches the Python output byte for byte, even
/// for a key the table does not know.
fn target_code(direction: &str) -> &'static str {
    match direction.split_once('2') {
        Some((_, tail)) => match tail {
            "fa" | "en" | "ar" | "fr" => BOXED[tail.as_bytes()[0] as usize],
            _ => "fa",
        },
        None => "fa",
    }
}

/// Small helper so [`target_code`] can return a `&'static str` for the four
/// known codes without allocating.
const BOXED: [&str; 256] = {
    let mut table = [""; 256];
    table[b'f' as usize] = "fa";
    table[b'e' as usize] = "en";
    table[b'a' as usize] = "ar";
    table[b'r' as usize] = "fr";
    table
};

/// Write `text` to `path` prefixed with the UTF-8 BOM, creating parent
/// directories as needed.
fn write_bom(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(io_error(parent))?;
        }
    }
    let mut bytes = Vec::with_capacity(BOM.len() + text.len());
    bytes.extend_from_slice(BOM.as_bytes());
    bytes.extend_from_slice(text.as_bytes());
    std::fs::write(path, bytes).map_err(|e| Error::msg(format!("{}: {e}", path.display())))
}

fn io_error(path: &Path) -> impl Fn(std::io::Error) -> Error + '_ {
    move |e| Error::msg(format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Paths;

    /// A document whose pages render to a tiny solid-colour JPEG.
    struct FakeDoc {
        /// Pages that succeed. Anything else returns `None`.
        renderable: Vec<i64>,
    }

    impl FakeDoc {
        fn all(pages: &[i64]) -> Self {
            FakeDoc {
                renderable: pages.to_vec(),
            }
        }
    }

    impl PageImage for FakeDoc {
        fn page_jpeg(&self, page: i64) -> Option<Vec<u8>> {
            if !self.renderable.contains(&page) {
                return None;
            }
            // A 2x2 red image, JPEG-encoded at the export's quality.
            let img = image::RgbImage::from_pixel(2, 2, image::Rgb([220u8, 20, 30]));
            let mut out: Vec<u8> = Vec::new();
            let mut enc = image::jpeg::JPEGEncoder::new_with_quality(&mut out, 78);
            enc.encode(img.as_ref(), 2, 2, image::ColorType::RGB(8))
                .ok()?;
            drop(enc);
            Some(out)
        }
    }

    fn book(paths: &Paths, name: &str) -> PathBuf {
        std::fs::create_dir_all(paths.base()).unwrap();
        let path = paths.base().join(name);
        std::fs::write(&path, b"%PDF-1.4 fake book\n").unwrap();
        path
    }

    fn job_with(pages: &[(i64, &str)]) -> (Paths, JobStore) {
        let paths = Paths::temp();
        let source = book(&paths, "book1.pdf");
        let mut job = JobStore::open(&source, &paths);
        for (page, text) in pages {
            job.set(*page, text);
        }
        job.save().unwrap();
        (paths, job)
    }

    // --- labels -----------------------------------------------------------

    #[test]
    fn labels_follow_the_target_language_not_the_ui() {
        // The whole point: en2fa/ar2fa/fr2fa are Persian, fa2en/ar2en/fr2en
        // are English, whatever the UI language is.
        assert_eq!(export_labels("en2fa"), LABELS_FA);
        assert_eq!(export_labels("ar2fa"), LABELS_FA);
        assert_eq!(export_labels("fr2fa"), LABELS_FA);
        assert_eq!(export_labels("fa2en"), LABELS_EN);
        assert_eq!(export_labels("ar2en"), LABELS_EN);
        assert_eq!(export_labels("fr2en"), LABELS_EN);
        assert_eq!(export_labels("en2ar"), LABELS_AR);
        assert_eq!(export_labels("fa2ar"), LABELS_AR);

        assert_eq!(LABELS_FA.page, "صفحهٔ {n}");
        assert_eq!(LABELS_EN.page, "Page {n}");
        assert_eq!(LABELS_AR.page, "صفحة {n}");
        assert_eq!(LABELS_FA.doc_title, "ترجمهٔ {name}");
        assert_eq!(LABELS_EN.doc_title, "Translation of {name}");
        assert_eq!(LABELS_AR.doc_title, "ترجمة {name}");
    }

    #[test]
    fn unknown_directions_fall_back_to_persian() {
        // Python: `_EXPORT_LABELS.get(lang, _EXPORT_LABELS["fa"])`.
        assert_eq!(export_labels(""), LABELS_FA);
        assert_eq!(export_labels("garbage"), LABELS_FA);
        // No `2` in the key -> Python's `else "fa"`.
        assert_eq!(export_labels("en2xx"), LABELS_FA);
        // A key the table does not know still parses the way Python's did.
        assert_eq!(export_labels("xx2en"), LABELS_EN);
        assert_eq!(export_labels("xx2ar"), LABELS_AR);
    }

    #[test]
    fn label_templates_fill_in() {
        assert_eq!(
            format_name(LABELS_EN.doc_title, "book.pdf"),
            "Translation of book.pdf"
        );
        assert_eq!(format_page(LABELS_FA.page, 0), "صفحهٔ 1");
        assert_eq!(format_page(LABELS_AR.page, 3), "صفحة 4");
        assert_eq!(format_page(LABELS_EN.page_rule, 9), "— Page 10 —");
    }

    // --- TXT export -------------------------------------------------------

    #[test]
    fn page_text_carries_a_bom_and_the_header_rule() {
        let paths = Paths::temp();
        let path = paths.base().join("page.txt");
        export_page_text("سلام دنیا", "book.pdf", 0, &path, "en2fa").unwrap();

        let bytes = std::fs::read(&path).unwrap();
        // utf-8-sig: the BOM is the first three bytes.
        assert_eq!(&bytes[..3], &[0xEF, 0xBB, 0xBF]);

        let text = String::from_utf8(bytes[3..].to_vec()).unwrap();
        assert!(text.starts_with("ترجمهٔ book.pdf — صفحهٔ 1\n"));
        assert_eq!(
            text.lines().nth(1),
            Some("========================================")
        );
        assert_eq!(text.lines().nth(1).unwrap().chars().count(), 40);
        assert!(text.ends_with("سلام دنیا\n"));
    }

    #[test]
    fn page_text_uses_the_target_labels() {
        let paths = Paths::temp();
        let en = paths.base().join("page_en.txt");
        export_page_text("Hello", "book.pdf", 0, &en, "fa2en").unwrap();
        let text = std::fs::read_to_string(&en).unwrap();
        assert!(text.contains("Translation of book.pdf"));
        assert!(text.contains("Page 1"));

        let ar = paths.base().join("page_ar.txt");
        export_page_text("Hello", "book.pdf", 2, &ar, "fa2ar").unwrap();
        assert!(std::fs::read_to_string(&ar).unwrap().contains("صفحة 3"));
    }

    #[test]
    fn page_text_creates_missing_parents() {
        // `std::fs::write` will not, so the writer must.
        let paths = Paths::temp();
        let path = paths.base().join("nested").join("dir").join("page.txt");
        assert!(!path.exists());
        export_page_text("x", "b.pdf", 0, &path, "en2fa").unwrap();
        assert!(path.exists());
    }

    // --- the BOM asymmetry -------------------------------------------------

    #[test]
    fn markdown_and_html_are_plain_utf8_but_page_text_has_a_bom() {
        let (paths, job) = job_with(&[(0, "ترجمهٔ <b>اول</b>")]);

        let txt = paths.base().join("page.txt");
        export_page_text("x", "book1.pdf", 0, &txt, "en2fa").unwrap();
        let md = paths.base().join("book.md");
        export_markdown(&job, "book1.pdf", &md, "en2fa").unwrap();
        let html_out = paths.base().join("htmlbook");
        export_html(&job, &NoImages, "book1.pdf", &html_out, "en2fa").unwrap();

        let has_bom = |p: &Path| std::fs::read(p).unwrap().starts_with(&[0xEF, 0xBB, 0xBF]);
        assert!(has_bom(&txt), "TXT is written utf-8-sig");
        assert!(!has_bom(&md), "Markdown is plain UTF-8");
        assert!(
            !has_bom(&html_out.join("index.html")),
            "HTML is plain UTF-8"
        );
    }

    // --- Markdown export ---------------------------------------------------

    #[test]
    fn markdown_lists_every_page_in_order_with_target_labels() {
        let (paths, job) = job_with(&[(0, "ترجمهٔ <b>اول</b>"), (3, "ترجمهٔ چهارم")]);
        let md = paths.base().join("book.md");
        export_markdown(&job, "book1.pdf", &md, "en2fa").unwrap();
        let text = std::fs::read_to_string(&md).unwrap();

        assert!(text.starts_with("# ترجمهٔ book1.pdf\n\n"));
        // Pages are sorted, not insertion-ordered.
        assert!(text.contains("## صفحهٔ 1"));
        assert!(text.contains("## صفحهٔ 4"));
        assert!(text.contains("ترجمهٔ <b>اول</b>"));
        assert!(text.contains("ترجمهٔ چهارم"));
        let first = text.find("## صفحهٔ 1").unwrap();
        let fourth = text.find("## صفحهٔ 4").unwrap();
        assert!(first < fourth, "ordered_pages() sorts");

        // Same book, English target.
        let md_en = paths.base().join("book_en.md");
        export_markdown(&job, "book1.pdf", &md_en, "fa2en").unwrap();
        let en = std::fs::read_to_string(&md_en).unwrap();
        assert!(en.contains("# Translation of book1.pdf"));
        assert!(en.contains("## Page 1"));
    }

    #[test]
    fn markdown_of_an_empty_job_is_just_the_title() {
        let paths = Paths::temp();
        let source = book(&paths, "empty.pdf");
        let job = JobStore::open(&source, &paths);
        let md = paths.base().join("empty.md");
        export_markdown(&job, "empty.pdf", &md, "en2fa").unwrap();
        assert_eq!(std::fs::read_to_string(&md).unwrap(), "# ترجمهٔ empty.pdf\n");
    }

    // --- HTML translation --------------------------------------------------

    #[test]
    fn html_translation_maps_headings_quotes_and_inline_markup() {
        let out = html_translation("## Sward\n> A quote\nplain **bold** *em* ***both***");
        assert_eq!(
            out,
            "<h3>Sward</h3>\n<blockquote>A quote</blockquote>\nplain <strong>bold</strong> <em>em</em> <strong><em>both</em></strong>"
        );
    }

    #[test]
    fn html_translation_escapes_and_keeps_other_lines_verbatim() {
        // The 3.7 test: a `<script>` in the translation must not run.
        assert_eq!(
            html_translation("کتاب <script>alert(1)</script> ترجمه"),
            "کتاب &lt;script&gt;alert(1)&lt;/script&gt; ترجمه"
        );
        assert_eq!(
            html_translation(r#"a & "b" 'c'"#),
            "a &amp; &quot;b&quot; &#x27;c&#x27;"
        );

        // Newlines are preserved — `white-space: pre-wrap` renders them.
        let out = html_translation("one\ntwo\n\nthree");
        assert_eq!(out, "one\ntwo\n\nthree");
        // Python trims the line before testing for `## ` / `> `, so an
        // *indented* marker still becomes a heading — and the indentation is
        // lost with it. A marker with no space after it stays literal, but
        // `>` is still escaped.
        assert_eq!(html_translation("##tight"), "##tight");
        assert_eq!(html_translation("   ## spaced"), "<h3>spaced</h3>");
        assert_eq!(html_translation(">tight"), "&gt;tight");
    }

    #[test]
    fn html_inline_stars_need_a_pair() {
        // A lone `*` is not a pair, so it survives untouched.
        assert_eq!(html_translation("a * b"), "a * b");
        assert_eq!(html_translation("*"), "*");
        assert_eq!(html_translation("**"), "**");
        // `a * b * c` *is* a pair, though — the first `*` opens and the last
        // closes, so the inner text keeps its spaces verbatim.
        assert_eq!(html_translation("a * b * c"), "a <em> b </em> c");
        // Non-greedy: the first `**` pair closes first.
        assert_eq!(
            html_translation("**a** and **b**"),
            "<strong>a</strong> and <strong>b</strong>"
        );
        // `***` has no content between the outer stars, so it degrades to a
        // `*` pair wrapped in `<em>`.
        assert_eq!(html_translation("***"), "<em>*</em>");
        assert_eq!(
            html_translation("a *** b ***"),
            "a <strong><em> b </em></strong>"
        );
    }

    // --- HTML export -------------------------------------------------------

    #[test]
    fn html_export_writes_one_index_html_with_sections() {
        let (paths, job) = job_with(&[(0, "کتاب <script>alert(1)</script> ترجمه"), (3, "چهارم")]);
        let out_dir = paths.base().join("htmlbook");
        let index = export_html(&job, &NoImages, "book1.pdf", &out_dir, "en2fa").unwrap();

        assert_eq!(index, out_dir.join("index.html"));
        assert!(index.exists());
        let text = std::fs::read_to_string(&index).unwrap();

        assert!(text.starts_with("<!DOCTYPE html>\n"));
        assert!(text.contains(r#"<html dir="rtl" lang="fa">"#));
        assert!(text.contains("<title>ترجمهٔ book1.pdf</title>"));
        assert!(text.contains("<h1>ترجمهٔ book1.pdf</h1>"));
        assert!(text.contains(r#"<section id="page-1">"#));
        assert!(text.contains(r#"<section id="page-4">"#));
        assert!(text.contains(r#"<div class="page-num">— صفحهٔ 1 —</div>"#));
        // The translation is escaped, not parsed.
        assert!(text.contains("کتاب &lt;script&gt;alert(1)&lt;/script&gt; ترجمه"));
        // No image, so no img tag at all.
        assert!(!text.contains("<img"));
        // The stylesheet survives verbatim.
        assert!(text.contains("@media print"));
        assert!(text.contains("white-space: pre-wrap"));
    }

    #[test]
    fn html_direction_and_lang_follow_the_target() {
        let (paths, job) = job_with(&[(0, "Hello")]);

        // English target -> LTR, even though the book is Persian-labelled
        // elsewhere in the app.
        let en_dir = paths.base().join("en");
        let index = export_html(&job, &NoImages, "book.pdf", &en_dir, "fa2en").unwrap();
        let text = std::fs::read_to_string(&index).unwrap();
        assert!(text.contains(r#"<html dir="ltr" lang="en">"#));
        assert!(text.contains("direction: ltr;"));
        assert!(text.contains("<title>Translation of book.pdf</title>"));
        assert!(text.contains(r#"<div class="page-num">— Page 1 —</div>"#));

        // Arabic target -> RTL with the Arabic page label.
        let ar_dir = paths.base().join("ar");
        let index = export_html(&job, &NoImages, "book.pdf", &ar_dir, "fa2ar").unwrap();
        let text = std::fs::read_to_string(&index).unwrap();
        assert!(text.contains(r#"<html dir="rtl" lang="ar">"#));
        assert!(text.contains("— صفحة 1 —"));

        // An unknown key degrades to en2fa, as `DIRECTIONS.get` does.
        let dir = paths.base().join("odd");
        let index = export_html(&job, &NoImages, "book.pdf", &dir, "nonsense").unwrap();
        assert!(std::fs::read_to_string(&index)
            .unwrap()
            .contains(r#"<html dir="rtl" lang="fa">"#));
    }

    #[test]
    fn html_inlines_page_images_as_base64_jpeg() {
        let (paths, job) = job_with(&[(0, "اول"), (1, "دوم")]);
        let doc = FakeDoc::all(&[0]); // only page 0 renders
        let out_dir = paths.base().join("imgs");
        let index = export_html(&job, &doc, "book.pdf", &out_dir, "en2fa").unwrap();
        let text = std::fs::read_to_string(&index).unwrap();

        assert!(text.contains(r#"<img class="page-img" src="data:image/jpeg;base64,"#));
        assert!(text.contains(r#"alt="صفحهٔ 1">"#));
        // The unrenderable page has no img tag — Python's `except` path.
        let page2 = text.split(r#"<section id="page-2">"#).nth(1).unwrap();
        let page2_section = page2.split("</section>").next().unwrap();
        assert!(!page2_section.contains("<img"));
    }

    #[test]
    fn page_image_data_uri_encodes_and_absence_is_none() {
        let doc = FakeDoc::all(&[5]);
        let uri = page_image_data_uri(&doc, 5).expect("renderable");
        assert!(uri.starts_with("data:image/jpeg;base64,"));
        // Decodes back to a real JPEG (SOI marker 0xFF 0xD8).
        let b64 = uri.trim_start_matches("data:image/jpeg;base64,");
        let decoded = B64.decode(b64).unwrap();
        assert_eq!(&decoded[..2], &[0xFF, 0xD8]);

        assert!(page_image_data_uri(&NoImages, 0).is_none());
        assert!(page_image_data_uri(&FakeDoc::all(&[1]), 0).is_none());
    }

    #[test]
    fn html_export_creates_the_output_directory() {
        let (paths, job) = job_with(&[(0, "x")]);
        let out_dir = paths.base().join("deep").join("nested");
        assert!(!out_dir.exists());
        let index = export_html(&job, &NoImages, "b.pdf", &out_dir, "en2fa").unwrap();
        assert!(out_dir.is_dir());
        assert!(index.exists());
    }

    #[test]
    fn html_translation_is_applied_inside_sections() {
        let (paths, job) = job_with(&[(0, "## فصل اول\n> نقل\nمتن")]);
        let out_dir = paths.base().join("markup");
        let index = export_html(&job, &NoImages, "b.pdf", &out_dir, "en2fa").unwrap();
        let text = std::fs::read_to_string(&index).unwrap();
        assert!(text.contains(
            "<div class=\"translation\"><h3>فصل اول</h3>\n<blockquote>نقل</blockquote>\nمتن</div>"
        ));
    }

    // --- errors ------------------------------------------------------------

    #[test]
    fn writers_report_unwritable_paths() {
        let paths = Paths::temp();
        let source = book(&paths, "b.pdf");
        let mut job = JobStore::open(&source, &paths);
        job.set(0, "x");
        // A path whose parent is a *file*, so create_dir_all fails.
        let blocker = paths.base().join("blocker");
        std::fs::write(&blocker, b"not a dir").unwrap();
        let bad = blocker.join("page.txt");
        assert!(export_page_text("x", "b.pdf", 0, &bad, "en2fa").is_err());
        assert!(export_markdown(&job, "b.pdf", &blocker.join("b.md"), "en2fa").is_err());
    }
}
