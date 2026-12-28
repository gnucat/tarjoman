//! Native EPUB structure: OPF metadata, TOC labels and the XHTML blocks.
//!
//! Ports `extract_epub_native`, `_XhtmlBlocks`, `_epub_render_blocks`,
//! `_word_set` and `epub_text_for_page` from `kaman_core.py`
//! (L5232–5582), plus the `_EPUB_CACHE` that makes a repeat lookup free.
//!
//! ## Why a tokenizer and not a DOM
//!
//! `_XhtmlBlocks` is an `HTMLParser` subclass, and `HTMLParser` is a *streaming
//! tokenizer with its own state machine*, not a tree walker. The block kind is
//! decided at the opening tag, text accumulates in a buffer, the block is
//! emitted when the enclosing block tag closes, and the enclosing kind is
//! restored from a stack on the way out. Spine documents are fed as **raw
//! text** (L5524) — never parsed into an element tree — so leniency matters
//! more than rigour: an unclosed `<p>` still flushes, and a stray `<` is just
//! text. [`XhtmlBlocks`] therefore reproduces `handle_starttag`,
//! `handle_endtag` and `handle_data` field for field rather than reaching for
//! a tree.
//!
//! Only `META-INF/container.xml`, the OPF and the nav/ncx documents go through
//! [`roxmltree`], which is what Python's `ET.fromstring` did for them.
//!
//! ## Reused, not re-ported
//!
//! - Block kinds are [`LineKind`], not a new enum: Python's EPUB kinds
//!   (`body`/`heading`/`quote`/`list`/`caption`/`footnote`) are exactly its
//!   [`LineKind::as_str`] values, and `LineKind` already carries the `Display`
//!   and `FromStr` impls. The two only differ in *rendering* — see
//!   [`render_blocks`], which marks up just headings and quotes, where the PDF
//!   renderer also marks captions, footnotes and lists.
//! - Whitespace collapsing and the deterministic cleanups come from
//!   [`page::clean_extracted_text`].
//!
//! ## Approximations
//!
//! - **Character references.** Python's `html.unescape` knows 2200+ named
//!   entities; [`decode_charrefs`] covers the ones that reach a book's XHTML
//!   plus every numeric form. An unlisted name stays verbatim, exactly as
//!   `unescape` leaves an unknown `&name;`.
//! - **No CDATA mode.** `HTMLParser` switches to raw-text mode inside
//!   `<script>`/`<style>`; the block parser drops that text anyway through its
//!   `_skip` counter, so the mode is unobservable here. The one visible
//!   difference is a `<` inside script source, which Python keeps as text and
//!   this parser would try to read as a tag — both are discarded.
//! - **[`word_set`] lowercases instead of casefolding.** `casefold()` and
//!   `to_lowercase()` differ only on ß/ligature special cases, none of which
//!   survive the `[a-z0-9']+` filter.
//! - **The cache key** is `(canonical path, size, mtime)` — Python's
//!   `(abspath, st_size, int(st_mtime))`.
//! - **Entry order is deterministic.** Python iterated `set(archive.namelist())`
//!   for the `.opf` fallback and the CSS pass, so that order was arbitrary;
//!   here it is the archive's own order.
//! - **A `<` that starts no tag** (`a < b`) is emitted as text and skipped one
//!   byte, the way `HTMLParser` does; HTML5's stricter rules are not applied.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::UNIX_EPOCH;

use regex::Regex;
use zip::ZipArchive;

use super::LineKind;
use crate::context::EpubNative;
use crate::page;

// ---------------------------------------------------------------------------
// Tag sets and patterns
// ---------------------------------------------------------------------------

/// `_XhtmlBlocks.BLOCK_TAGS` (L5240): the tags that start and end a block.
const BLOCK_TAGS: [&str; 16] = [
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "blockquote",
    "figcaption",
    "caption",
    "div",
    "section",
    "article",
    "aside",
    "tr",
];

/// `_XhtmlBlocks.SKIP_TAGS` (L5243): their contents are not book text.
const SKIP_TAGS: [&str; 3] = ["script", "style", "nav"];

/// The extensions a spine `href` may have when its `media-type` is missing —
/// Python's `href.endswith((".xhtml", ".html", ".htm"))`.
const SPINE_HTML_EXTS: [&str; 3] = [".xhtml", ".html", ".htm"];

/// `_NAV_LINK_RE` (L4695). `page.rs` owns an identical copy for
/// [`page::clean_extracted_text`], but it is private there and `page.rs` is not
/// in this slice's write scope.
static NAV_LINK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(?:back to text|return to text|back to note|return to note|",
        r"back to content|jump back)\b\.?"
    ))
    .unwrap()
});

/// Python's `re.fullmatch(r"\s*\d{1,3}\s*", data)` — a note link's whole text
/// is a short number.
static NOTE_NUMBER_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*\d{1,3}\s*$").unwrap());

/// `_flush`'s bold-heading promotion: `re.fullmatch(r"\*\*.+\*\*", text)`.
static BOLD_HEADING_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\*\*.+\*\*$").unwrap());

/// `_flush`'s `re.sub(r"\s+(\[\^\d+\])", r"\1", text)`: a footnote marker
/// never carries a space in front of it.
static MARKER_SPACE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+(\[\^\d+\])").unwrap());

/// The indented-block-quote margin: `margin` + `margin-left` ending in a
/// non-trivial `em` or a 2-digit `px` value.
static QUOTE_MARGIN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|\s)(?:[1-9]\d*(?:\.\d+)?em|\d{2,}px)\s*$").unwrap());

/// The class-rule scan in `extract_epub_native` (L5508).
static CSS_CLASS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.([\w-]+)\s*\{([^}]*)\}").unwrap());

/// `_word_set`'s `re.findall(r"[a-z0-9']+", text.casefold())`.
static WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z0-9']+").unwrap());

/// `_epub_render_blocks`'s `re.sub(r"^\*+|\*+$", "", text)`.
///
/// Deliberately *not* [`super::strip_emphasis_edges`]: that one appends the
/// `.strip()` the PDF path has at L5108, and this path does not.
static EDGE_STARS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\*+|\*+$").unwrap());

// ---------------------------------------------------------------------------
// Character references
// ---------------------------------------------------------------------------

/// One class's declarations, from a `.css` rule body.
pub type ClassStyle = HashMap<String, String>;

/// `html.unescape` for the entities that reach a book's XHTML, plus every
/// numeric form.
///
/// Python's `convert_charrefs=True` decodes each text run as a whole; this
/// does the same. An ampersand that starts no known reference is copied
/// through, matching `unescape`'s behaviour for an unknown `&name;`.
pub fn decode_charrefs(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        let Some(idx) = rest.find('&') else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..idx]);
        let tail = &rest[idx + 1..];
        // Python's charref regex allows at most 32 word characters, or a
        // `#`-led numeric reference.
        let name = match tail.find(';') {
            Some(semi) if semi <= 32 => &tail[..semi],
            _ => {
                out.push('&');
                rest = tail;
                continue;
            }
        };
        if name.is_empty() || name.len() > 32 {
            out.push('&');
            rest = tail;
            continue;
        }
        // A numeric reference yields a character; a named one yields a fixed
        // string. Both are pushed straight away, so neither has to outlive the
        // call.
        let consumed = if let Some(digits) = name.strip_prefix('#') {
            match numeric_char(digits) {
                Some(c) => {
                    out.push(c);
                    true
                }
                None => false,
            }
        } else if name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            match named_entity(name) {
                Some(replacement) => {
                    out.push_str(replacement);
                    true
                }
                None => false,
            }
        } else {
            false
        };
        if consumed {
            rest = &tail[name.len() + 1..];
        } else {
            out.push('&');
            rest = tail;
        }
    }
    out
}

/// `&#123;` / `&#x1F;` → the character. An out-of-range or malformed
/// reference is left alone, as `html.unescape` leaves it.
fn numeric_char(digits: &str) -> Option<char> {
    let (radix, body) = match digits.strip_prefix(['x', 'X']) {
        Some(hex) => (16, hex),
        None => (10, digits),
    };
    if body.is_empty() {
        return None;
    }
    char::from_u32(u32::from_str_radix(body, radix).ok()?)
}

/// The named references this parser knows. Everything else falls through.
fn named_entity(name: &str) -> Option<&'static str> {
    Some(match name {
        "amp" => "&",
        "lt" => "<",
        "gt" => ">",
        "quot" => "\"",
        "apos" => "'",
        "nbsp" => "\u{A0}",
        "iexcl" => "\u{A1}",
        "cent" => "\u{A2}",
        "pound" => "\u{A3}",
        "curren" => "\u{A4}",
        "yen" => "\u{A5}",
        "brvbar" => "\u{A6}",
        "sect" => "\u{A7}",
        "uml" => "\u{A8}",
        "copy" => "\u{A9}",
        "ordf" => "\u{AA}",
        "laquo" => "\u{AB}",
        "not" => "\u{AC}",
        "shy" => "\u{AD}",
        "reg" => "\u{AE}",
        "macr" => "\u{AF}",
        "deg" => "\u{B0}",
        "plusmn" => "\u{B1}",
        "sup2" => "\u{B2}",
        "sup3" => "\u{B3}",
        "acute" => "\u{B4}",
        "micro" => "\u{B5}",
        "para" => "\u{B6}",
        "middot" => "\u{B7}",
        "cedil" => "\u{B8}",
        "sup1" => "\u{B9}",
        "ordm" => "\u{BA}",
        "raquo" => "\u{BB}",
        "frac14" => "\u{BC}",
        "frac12" => "\u{BD}",
        "frac34" => "\u{BE}",
        "iquest" => "\u{BF}",
        "times" => "\u{D7}",
        "divide" => "\u{F7}",
        "ndash" => "\u{2013}",
        "mdash" => "\u{2014}",
        "lsquo" => "\u{2018}",
        "rsquo" => "\u{2019}",
        "sbquo" => "\u{201A}",
        "ldquo" => "\u{201C}",
        "rdquo" => "\u{201D}",
        "bdquo" => "\u{201E}",
        "dagger" => "\u{2020}",
        "Dagger" => "\u{2021}",
        "bull" => "\u{2022}",
        "hellip" => "\u{2026}",
        "permil" => "\u{2030}",
        "prime" => "\u{2032}",
        "Prime" => "\u{2033}",
        "lsaquo" => "\u{2039}",
        "rsaquo" => "\u{203A}",
        "oline" => "\u{203E}",
        "frasl" => "\u{2044}",
        "euro" => "\u{20AC}",
        "trade" => "\u{2122}",
        "larr" => "\u{2190}",
        "uarr" => "\u{2191}",
        "rarr" => "\u{2192}",
        "darr" => "\u{2193}",
        "harr" => "\u{2194}",
        "minus" => "\u{2212}",
        "lowast" => "\u{2217}",
        "radic" => "\u{221A}",
        "infin" => "\u{221E}",
        "ang" => "\u{2220}",
        "and" => "\u{2227}",
        "or" => "\u{2228}",
        "cap" => "\u{2229}",
        "cup" => "\u{222A}",
        "int" => "\u{222B}",
        "there4" => "\u{2234}",
        "sim" => "\u{223C}",
        "cong" => "\u{2245}",
        "asymp" => "\u{2248}",
        "ne" => "\u{2260}",
        "equiv" => "\u{2261}",
        "le" => "\u{2264}",
        "ge" => "\u{2265}",
        "sub" => "\u{2282}",
        "sup" => "\u{2283}",
        "sube" => "\u{2286}",
        "supe" => "\u{2287}",
        "oplus" => "\u{2295}",
        "otimes" => "\u{2297}",
        "perp" => "\u{22A5}",
        "sdot" => "\u{22C5}",
        "lceil" => "\u{2308}",
        "rceil" => "\u{2309}",
        "lfloor" => "\u{230A}",
        "rfloor" => "\u{230B}",
        "lang" => "\u{2329}",
        "rang" => "\u{232A}",
        "loz" => "\u{25CA}",
        "spades" => "\u{2660}",
        "clubs" => "\u{2663}",
        "hearts" => "\u{2665}",
        "diams" => "\u{2666}",
        "ensp" => "\u{2002}",
        "emsp" => "\u{2003}",
        "thinsp" => "\u{2009}",
        "zwnj" => "\u{200C}",
        "zwj" => "\u{200D}",
        "lrm" => "\u{200E}",
        "rlm" => "\u{200F}",
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// The parsed document
// ---------------------------------------------------------------------------

/// One structural unit of a spine document — Python's block dict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpubBlock {
    /// What the block renders as. Python's strings are exactly
    /// [`LineKind::as_str`].
    pub kind: LineKind,
    /// The whitespace-collapsed, cleaned text.
    pub text: String,
    /// The element's `id`, when it had one — the key into [`EpubDocument::notes`].
    pub id: Option<String>,
    /// The archive entry the block came from. Empty until the caller fills it
    /// in, because [`XhtmlBlocks`] does not know it.
    pub href: String,
}

/// A parsed EPUB: `extract_epub_native`'s return dict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpubDocument {
    /// `<dc:title>` from the OPF.
    pub title: String,
    /// `<dc:creator>` from the OPF.
    pub author: String,
    /// TOC labels collected from the nav/ncx documents, in manifest order.
    pub toc: Vec<String>,
    /// The spine blocks, in reading order.
    pub blocks: Vec<EpubBlock>,
    /// `id -> text` for every block that carried an `id`.
    pub notes: HashMap<String, String>,
    /// The text of every [`LineKind::Heading`] block.
    pub headings: Vec<String>,
}

impl EpubDocument {
    /// Open and parse an EPUB, reusing a cached parse when the file has not
    /// changed.
    ///
    /// The cache key is `(canonical path, size, mtime)` — Python's
    /// `(abspath, st_size, int(st_mtime))` — and the cache is dropped whole
    /// once it holds more than four entries, exactly as `_EPUB_CACHE` was.
    pub fn open(path: impl AsRef<Path>) -> Option<Arc<EpubDocument>> {
        let path = path.as_ref();
        let key = cache_key(path)?;
        {
            let cache = CACHE.lock().ok()?;
            if let Some(hit) = cache.get(&key) {
                return Some(Arc::clone(hit));
            }
        }
        let file = File::open(path).ok()?;
        let doc = Arc::new(Self::from_zip(file)?);
        let mut cache = CACHE.lock().ok()?;
        if cache.len() > 4 {
            cache.clear();
        }
        cache.insert(key, Arc::clone(&doc));
        Some(doc)
    }

    /// Parse an EPUB from any seekable reader. Testable without a file.
    pub fn from_zip<R: Read + Seek>(reader: R) -> Option<EpubDocument> {
        let mut archive = ZipArchive::new(reader).ok()?;
        // `file_names()` borrows the archive, so the names are copied out
        // before any `by_name` call takes `&mut`.
        let names: Vec<String> = archive
            .file_names()
            .filter_map(|n| n.ok())
            .map(|n| n.into_owned())
            .collect();
        let in_archive = |name: &str| names.iter().any(|n| n == name);

        let opf_path = find_opf_path(&mut archive, &names)?;
        let opf_text = read_entry_str(&mut archive, &opf_path)?;
        let opf = roxmltree::Document::parse(&opf_text).ok()?;
        // `os.path.dirname(opf_path)`.
        let base = opf_path.rsplit_once('/').map_or("", |(dir, _)| dir);

        // --- manifest / spine / metadata ------------------------------------
        // A `Vec` keyed by `id`, not a map: Python's dict keeps insertion
        // order, and the TOC pass iterates the manifest in that order.
        let mut manifest: Vec<ManifestItem> = Vec::new();
        let mut spine: Vec<String> = Vec::new();
        let mut title = String::new();
        let mut author = String::new();
        for node in opf.descendants() {
            if !node.is_element() {
                continue;
            }
            let tag = node.tag_name().name();
            match tag {
                "item" => {
                    let Some(id) = node.attribute("id") else {
                        continue;
                    };
                    if id.is_empty() {
                        continue;
                    }
                    let item = ManifestItem {
                        id: id.to_string(),
                        href: node.attribute("href").unwrap_or("").to_string(),
                        media: node.attribute("media-type").unwrap_or("").to_string(),
                        properties: node.attribute("properties").unwrap_or("").to_string(),
                    };
                    // `manifest[id] = ...` — a repeated id overwrites in place.
                    match manifest.iter_mut().find(|m| m.id == item.id) {
                        Some(slot) => *slot = item,
                        None => manifest.push(item),
                    }
                }
                "itemref" => {
                    if let Some(idref) = node.attribute("idref") {
                        if !idref.is_empty() {
                            spine.push(idref.to_string());
                        }
                    }
                }
                // `and el.text and not title` (L5478) — the first non-empty
                // `<dc:title>` / `<dc:creator>` wins, later ones are ignored.
                "title" | "creator" => {
                    let slot = if tag == "title" {
                        &mut title
                    } else {
                        &mut author
                    };
                    let Some(text) = node.text() else { continue };
                    let trimmed = text.trim();
                    if slot.is_empty() && !trimmed.is_empty() {
                        *slot = trimmed.to_string();
                    }
                }
                _ => {}
            }
        }

        // --- TOC -------------------------------------------------------------
        let mut toc: Vec<String> = Vec::new();
        for item in &manifest {
            // `"nav" in props` is a *substring* test in Python.
            if !item.properties.contains("nav") && item.media != "application/x-dtbncx+xml" {
                continue;
            }
            let target = resolve_href(base, &names, &item.href);
            let Some(nav_text) = read_entry_str(&mut archive, &target) else {
                continue;
            };
            let Ok(root) = roxmltree::Document::parse(&nav_text) else {
                continue;
            };
            for node in root.descendants() {
                if !node.is_element() {
                    continue;
                }
                let tag = node.tag_name().name();
                if tag != "a" && tag != "text" {
                    continue;
                }
                let Some(raw) = node.text() else { continue };
                if raw.trim().is_empty() {
                    continue;
                }
                let label = collapse_ws(raw);
                if !label.is_empty() && !toc.contains(&label) {
                    toc.push(label);
                }
            }
        }

        // --- class styles ----------------------------------------------------
        let class_styles = collect_class_styles(&mut archive, &names);

        // --- the spine -------------------------------------------------------
        let mut blocks: Vec<EpubBlock> = Vec::new();
        let mut notes: HashMap<String, String> = HashMap::new();
        for idref in &spine {
            let Some(item) = manifest.iter().find(|m| m.id == *idref) else {
                continue;
            };
            if !item.media.contains("html")
                && !SPINE_HTML_EXTS.iter().any(|ext| item.href.ends_with(*ext))
            {
                continue;
            }
            let target = resolve_href(base, &names, &item.href);
            if !in_archive(&target) {
                continue;
            }
            let Some(raw) = read_entry_str(&mut archive, &target) else {
                continue;
            };
            let mut parser = XhtmlBlocks::new(class_styles.clone());
            parser.feed(&raw);
            parser.finish();
            for block in parser.blocks() {
                blocks.push(EpubBlock {
                    kind: block.kind,
                    text: block.text.clone(),
                    id: block.id.clone(),
                    href: target.clone(),
                });
            }
            notes.extend(parser.notes().iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        if blocks.is_empty() {
            return None;
        }
        let headings: Vec<String> = blocks
            .iter()
            .filter(|b| b.kind == LineKind::Heading)
            .map(|b| b.text.clone())
            .collect();

        Some(EpubDocument {
            title,
            author,
            toc,
            blocks,
            notes,
            headings,
        })
    }

    /// The [`EpubNative`] view `build_book_context` consumes.
    pub fn to_native(&self) -> EpubNative {
        EpubNative {
            title: self.title.clone(),
            author: self.author.clone(),
            toc: self.toc.clone(),
            headings: self.headings.clone(),
            notes: self.notes.clone(),
        }
    }
}

/// One `<item>` from the OPF manifest.
#[derive(Debug, Clone)]
struct ManifestItem {
    id: String,
    href: String,
    media: String,
    properties: String,
}

/// Drop the whole EPUB cache. Only useful in tests and after a long edit
/// session; Python had no equivalent because `_EPUB_CACHE` was module-level.
pub fn epub_cache_clear() {
    if let Ok(mut cache) = CACHE.lock() {
        cache.clear();
    }
}

type CacheKey = (String, i64, i64);

static CACHE: LazyLock<Mutex<HashMap<CacheKey, Arc<EpubDocument>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// `(abspath, st_size, int(st_mtime))`.
fn cache_key(path: &Path) -> Option<CacheKey> {
    let meta = std::fs::metadata(path).ok()?;
    let size = i64::try_from(meta.len()).unwrap_or(i64::MAX);
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let key_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Some((key_path.to_string_lossy().into_owned(), size, mtime))
}

// ---------------------------------------------------------------------------
// Zip / XML helpers
// ---------------------------------------------------------------------------

/// Read one archive entry, or `None` when it is missing or unreadable.
fn read_entry<R: Read + Seek>(archive: &mut ZipArchive<R>, name: &str) -> Option<Vec<u8>> {
    let mut file = archive.by_name(name).ok()?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).ok()?;
    Some(buf)
}

/// Read one entry as text. `decode("utf-8", "replace")` is
/// [`String::from_utf8_lossy`].
fn read_entry_str<R: Read + Seek>(archive: &mut ZipArchive<R>, name: &str) -> Option<String> {
    let bytes = read_entry(archive, name)?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// The OPF's archive path: `META-INF/container.xml`'s first non-empty
/// `full-path`, else the first `.opf` entry.
fn find_opf_path<R: Read + Seek>(archive: &mut ZipArchive<R>, names: &[String]) -> Option<String> {
    // A missing *or* unparseable container falls through to the `.opf`
    // fallback: Python's `read_xml` swallows both into `None`, and the
    // `if container is not None` guard leaves `opf_path` falsy either way.
    if let Some(container_text) = read_entry_str(archive, "META-INF/container.xml") {
        if let Ok(container) = roxmltree::Document::parse(&container_text) {
            for node in container.descendants() {
                if !node.is_element() || node.tag_name().name() != "rootfile" {
                    continue;
                }
                if let Some(full_path) = node.attribute("full-path") {
                    if !full_path.is_empty() {
                        return Some(full_path.to_string());
                    }
                }
            }
        }
    }
    names.iter().find(|n| n.ends_with(".opf")).cloned()
}

/// `urllib.parse.unquote`, byte-wise so `%C3%A9` decodes to `é`.
fn url_unquote(text: &str) -> String {
    if !text.contains('%') {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(byte) = u8::from_str_radix(&text[i + 1..i + 3], 16) {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `os.path.normpath(os.path.join(base, href)).replace("\\", "/")`.
///
/// `os.path.join` discards `base` when `href` is absolute; `normpath` drops
/// `.` and empty components, collapses `a/../b`, and keeps a leading `..` only
/// on a relative path.
fn join_norm(base: &str, href: &str) -> String {
    // Both `href` being absolute and `base` being empty drop `base`: the first
    // is `os.path.join`'s rule, the second makes the join a no-op anyway.
    let joined = if href.starts_with('/') || base.is_empty() {
        href.to_string()
    } else {
        format!("{}/{}", base.trim_end_matches('/'), href)
    };
    let absolute = joined.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for comp in joined.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp == ".." {
            // `normpath` pops unconditionally while anything precedes it, and
            // keeps the leading `..` only on a relative path: `OEBPS/../../b`
            // is `../b`, `OEBPS/..` is `.`.
            if let Some(last) = parts.last() {
                if *last == ".." {
                    parts.push("..");
                } else {
                    parts.pop();
                }
            } else if !absolute {
                parts.push("..");
            }
            continue;
        }
        parts.push(comp);
    }
    if parts.is_empty() {
        return if absolute {
            "/".to_string()
        } else {
            ".".to_string()
        };
    }
    let out = parts.join("/");
    if absolute {
        format!("/{out}")
    } else {
        out
    }
}

/// `resolve(href)`: unquoted, fragment-stripped, joined onto the OPF's
/// directory, and kept only when the result is a real archive entry.
fn resolve_href(base: &str, names: &[String], href: &str) -> String {
    let bare = url_unquote(href.split('#').next().unwrap_or(""));
    let joined = join_norm(base, &bare).replace('\\', "/");
    if names.iter().any(|n| n == joined.as_str()) {
        joined
    } else {
        bare
    }
}

/// `re.findall(r"\.([\w-]+)\s*\{([^}]*)\}", css)` → one class's declarations.
///
/// A repeated class *replaces* its declarations rather than merging them,
/// straight from `class_styles[cls] = props`.
pub fn parse_css(css: &str) -> HashMap<String, ClassStyle> {
    let mut out: HashMap<String, ClassStyle> = HashMap::new();
    for captures in CSS_CLASS_RE.captures_iter(css) {
        let (Some(class), Some(body)) = (captures.get(1), captures.get(2)) else {
            continue;
        };
        let mut props: ClassStyle = ClassStyle::new();
        for decl in body.as_str().split(';') {
            if let Some((key, value)) = decl.split_once(':') {
                props.insert(key.trim().to_string(), value.trim().to_string());
            }
        }
        out.insert(class.as_str().to_string(), props);
    }
    out
}

/// Every `.css` entry's rules, in archive order — later files overwrite an
/// earlier file's class of the same name.
fn collect_class_styles<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    names: &[String],
) -> HashMap<String, ClassStyle> {
    let mut out: HashMap<String, ClassStyle> = HashMap::new();
    for name in names.iter().filter(|n| n.ends_with(".css")) {
        let Some(css) = read_entry_str(archive, name) else {
            continue;
        };
        out.extend(parse_css(&css));
    }
    out
}

// ---------------------------------------------------------------------------
// The XHTML block tokenizer
// ---------------------------------------------------------------------------

/// `_XhtmlBlocks` (L5237): XHTML → structured blocks with italics, bold and
/// footnote markers.
///
/// A streaming state machine mirroring Python's `HTMLParser` subclass. Drive it
/// with [`XhtmlBlocks::feed`] and then [`XhtmlBlocks::finish`] — the trailing
/// block only exists after the explicit flush, exactly as
/// `parser.feed(raw); parser._flush()` did.
#[derive(Debug)]
pub struct XhtmlBlocks {
    class_styles: HashMap<String, ClassStyle>,
    blocks: Vec<EpubBlock>,
    notes: HashMap<String, String>,
    /// `(kind, id)` saved by each opening block tag.
    stack: Vec<(LineKind, Option<String>)>,
    buf: String,
    kind: LineKind,
    id: Option<String>,
    /// How many `SKIP_TAGS` are open.
    skip: usize,
    link: Option<String>,
    /// The largest `<big>`/`<small>` scale seen in the current block.
    block_max_scale: f64,
    /// The markers each open `<span>` pushed, for the matching `</span>`.
    span_styles: Vec<String>,
    scale_stack: Vec<f64>,
}

impl XhtmlBlocks {
    /// A parser over `class_styles`, copied — the caller keeps its own.
    pub fn new(class_styles: HashMap<String, ClassStyle>) -> Self {
        XhtmlBlocks {
            class_styles,
            blocks: Vec::new(),
            notes: HashMap::new(),
            stack: Vec::new(),
            buf: String::new(),
            kind: LineKind::Body,
            id: None,
            skip: 0,
            link: None,
            block_max_scale: 1.0,
            span_styles: Vec::new(),
            scale_stack: Vec::new(),
        }
    }

    /// Feed raw XHTML. Python's `HTMLParser.feed` buffers a tag split across
    /// calls; the whole document is fed at once here, so no buffering is
    /// needed.
    pub fn feed(&mut self, html: &str) {
        let bytes = html.as_bytes();
        let len = bytes.len();
        let mut i = 0;
        while i < len {
            if bytes[i] == b'<' {
                i = self.consume_tag(html, i);
                continue;
            }
            let start = i;
            while i < len && bytes[i] != b'<' {
                i += 1;
            }
            if self.skip == 0 {
                self.handle_data(&decode_charrefs(&html[start..i]));
            }
        }
    }

    /// `_flush()`: emit whatever is buffered as one block.
    pub fn finish(&mut self) {
        self.flush();
    }

    /// The blocks parsed so far. `href` is empty — the caller knows the
    /// archive entry, the parser does not.
    pub fn blocks(&self) -> &[EpubBlock] {
        &self.blocks
    }

    /// The `id -> text` map for the blocks that carried an `id`.
    pub fn notes(&self) -> &HashMap<String, String> {
        &self.notes
    }

    /// `_flush` (L5257).
    ///
    /// Note that it does *not* reset `_kind` or `_id`: those are only restored
    /// by the enclosing block tag's end handler, so a heading promoted here
    /// stays promoted for the rest of the block.
    fn flush(&mut self) {
        let text = page::clean_extracted_text(&collapse_ws(&self.buf));
        let mut kind = self.kind;
        // A `<big>`-nested Calibre heading: the block's font scale is large.
        if self.block_max_scale >= 1.3
            && !text.is_empty()
            && text.chars().count() <= 160
            && kind == LineKind::Body
        {
            kind = LineKind::Heading;
        }
        if BOLD_HEADING_RE.is_match(&text)
            && text.chars().count() <= 120
            && !text.ends_with(['.', ',', ';'])
            && kind == LineKind::Body
        {
            kind = LineKind::Heading;
        }
        self.block_max_scale = 1.0;
        let text = MARKER_SPACE_RE.replace_all(&text, "$1").into_owned();
        if !text.is_empty() {
            self.blocks.push(EpubBlock {
                kind,
                text: text.clone(),
                id: self.id.clone(),
                href: String::new(),
            });
            // `if self._id:` — an empty `id=""` is present but falsy.
            if let Some(id) = self.id.as_deref() {
                if !id.is_empty() {
                    self.notes.insert(id.to_string(), text);
                }
            }
        }
        self.buf.clear();
    }

    /// `handle_starttag` (L5276).
    fn handle_starttag(&mut self, tag: &str, attrs: &[(String, Option<String>)]) {
        if SKIP_TAGS.contains(&tag) {
            self.skip += 1;
            return;
        }
        if self.skip > 0 {
            return;
        }
        if BLOCK_TAGS.contains(&tag) {
            self.flush();
            self.stack.push((self.kind, self.id.clone()));
            let style = class_style(attrs, &self.class_styles);
            let size_em = em_size(style.get("font-size").map(String::as_str).unwrap_or(""));
            let mut margin_left = String::new();
            margin_left.push_str(style.get("margin").map(String::as_str).unwrap_or(""));
            margin_left.push_str(style.get("margin-left").map(String::as_str).unwrap_or(""));
            let centered_bold = style.get("font-weight").map(String::as_str) == Some("bold")
                && style.get("text-align").map(String::as_str) == Some("center");
            // The order is Python's `if`/`elif` chain, and each arm matters.
            // Python's first two arms (`<h1>`–`<h6>`, and a `>= 1.25em` or
            // centred-bold class) both set `heading`, so they are one arm.
            if (tag.starts_with('h') && tag.len() == 2) || size_em >= 1.25 || centered_bold {
                self.kind = LineKind::Heading;
            } else if QUOTE_MARGIN_RE.is_match(margin_left.trim()) {
                self.kind = LineKind::Quote;
            } else if size_em <= 0.82 && tag == "p" {
                self.kind = LineKind::Footnote;
            } else if tag == "blockquote" {
                self.kind = LineKind::Quote;
            } else if tag == "li" {
                self.kind = LineKind::List;
            } else if tag == "figcaption" || tag == "caption" {
                self.kind = LineKind::Caption;
            } else if matches!(tag, "p" | "div")
                && matches!(
                    self.kind,
                    LineKind::Quote | LineKind::List | LineKind::Caption
                )
            {
                // A paragraph inside a quote/list/caption keeps that kind.
            } else {
                self.kind = LineKind::Body;
            }
            self.id = attrs
                .iter()
                .find(|(k, _)| k == "id")
                .and_then(|(_, v)| v.clone());
        } else if matches!(tag, "em" | "i") {
            self.buf.push('*');
        } else if matches!(tag, "strong" | "b") {
            self.buf.push_str("**");
        } else if tag == "span" {
            let mut style = class_style(attrs, &self.class_styles);
            // The class-derived rules come first, per class, then the built-in
            // shorthand classes — the same order as Python's loop body.
            for cls in attribute(attrs, "class").split_whitespace() {
                if let Some(rules) = self.class_styles.get(cls) {
                    style.extend(rules.clone());
                }
                if matches!(cls, "italic" | "em" | "i") {
                    style.insert("font-style".to_string(), "italic".to_string());
                }
                if matches!(cls, "bold" | "strong" | "b") {
                    style.insert("font-weight".to_string(), "bold".to_string());
                }
            }
            let marker = if style.get("vertical-align").map(String::as_str) == Some("super") {
                "[^"
            } else if style.get("font-style").map(String::as_str) == Some("italic")
                && style.get("font-weight").map(String::as_str) == Some("bold")
            {
                "***"
            } else if style.get("font-style").map(String::as_str) == Some("italic") {
                "*"
            } else if style.get("font-weight").map(String::as_str) == Some("bold") {
                "**"
            } else {
                ""
            };
            self.span_styles.push(marker.to_string());
            if !marker.is_empty() {
                self.buf.push_str(marker);
            }
        } else if matches!(tag, "big" | "small") {
            let style = class_style(attrs, &self.class_styles);
            let default = if tag == "big" { 1.2 } else { 0.85 };
            let scale = em_scale(
                style.get("font-size").map(String::as_str).unwrap_or(""),
                default,
            );
            self.scale_stack.push(scale);
            let current = self.scale_stack.iter().product::<f64>();
            self.block_max_scale = self.block_max_scale.max(current);
        } else if tag == "br" {
            self.buf.push(' ');
        } else if tag == "a" {
            self.link = Some(attribute(attrs, "href").to_string());
        } else if tag == "sup" {
            self.buf.push_str("[^");
        } else if matches!(tag, "td" | "th") {
            // Only between cells that already hold something.
            if !self.buf.trim().is_empty() {
                self.buf.push_str(" | ");
            }
        }
    }

    /// `handle_endtag` (L5372).
    fn handle_endtag(&mut self, tag: &str) {
        if SKIP_TAGS.contains(&tag) {
            self.skip = self.skip.saturating_sub(1);
            return;
        }
        if self.skip > 0 {
            return;
        }
        if BLOCK_TAGS.contains(&tag) {
            self.flush();
            if let Some((kind, id)) = self.stack.pop() {
                self.kind = kind;
                self.id = id;
            }
        } else if matches!(tag, "em" | "i") {
            self.buf.push('*');
        } else if matches!(tag, "strong" | "b") {
            self.buf.push_str("**");
        } else if tag == "span" {
            let marker = self.span_styles.pop().unwrap_or_default();
            if marker == "[^" {
                self.buf.push(']');
            } else if !marker.is_empty() {
                self.buf.push_str(&marker);
            }
        } else if matches!(tag, "big" | "small") {
            self.scale_stack.pop();
        } else if tag == "sup" {
            self.buf.push(']');
        } else if tag == "a" {
            self.link = None;
        }
    }

    /// `handle_data` (L5402).
    fn handle_data(&mut self, data: &str) {
        if self.skip > 0 {
            return;
        }
        if let Some(link) = self.link.as_deref() {
            // "Back to text" navigation is not book text.
            if NAV_LINK_RE.is_match(data) {
                return;
            }
            // A note link: the number inside `<a href="#note">` becomes `[^n]`.
            if link.contains('#')
                && NOTE_NUMBER_RE.is_match(data)
                && !self.buf.trim_end().ends_with("[^")
            {
                self.buf.push_str(&format!("[^{}]", data.trim()));
                return;
            }
        }
        self.buf.push_str(data);
    }

    /// Scan one tag (or comment/declaration) starting at the `<`.
    ///
    /// Returns the index just past it. Tolerant by design: an unterminated tag
    /// ends the scan, and a `<` that starts no tag is emitted as text.
    fn consume_tag(&mut self, html: &str, start: usize) -> usize {
        let bytes = html.as_bytes();
        let len = bytes.len();
        let mut j = start + 1;
        if j >= len {
            // A trailing `<`: text.
            self.handle_data("<");
            return len;
        }
        // Comments, CDATA sections, doctypes and processing instructions are
        // skipped whole.
        if html[j..].starts_with("!--") {
            return match html[j + 3..].find("-->") {
                Some(rel) => j + 3 + rel + 3,
                None => len,
            };
        }
        if html[j..].starts_with("![CDATA[") {
            return match html[j + 8..].find("]]>") {
                Some(rel) => j + 8 + rel + 3,
                None => len,
            };
        }
        if bytes[j] == b'!' || bytes[j] == b'?' {
            while j < len && bytes[j] != b'>' {
                j += 1;
            }
            return (j + 1).min(len);
        }
        let closing = bytes[j] == b'/';
        if closing {
            j += 1;
        }
        if j >= len || !bytes[j].is_ascii_alphabetic() {
            // `< 3` or `<` alone: `HTMLParser` passes the `<` through as data.
            self.handle_data("<");
            return start + 1;
        }
        let name_start = j;
        while j < len && !bytes[j].is_ascii_whitespace() && bytes[j] != b'>' && bytes[j] != b'/' {
            j += 1;
        }
        let tag = html[name_start..j].to_lowercase();

        let mut attrs: Vec<(String, Option<String>)> = Vec::new();
        let mut self_closing = false;
        loop {
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j >= len {
                break;
            }
            match bytes[j] {
                b'>' => {
                    j += 1;
                    break;
                }
                b'/' => {
                    self_closing = true;
                    j += 1;
                    continue;
                }
                _ => {}
            }
            let attr_start = j;
            while j < len
                && bytes[j] != b'='
                && !bytes[j].is_ascii_whitespace()
                && bytes[j] != b'>'
                && bytes[j] != b'/'
            {
                j += 1;
            }
            if j == attr_start {
                // A stray `/` or `=`; step over it rather than spin.
                j += 1;
                continue;
            }
            let name = html[attr_start..j].to_lowercase();
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let value = if j < len && bytes[j] == b'=' {
                j += 1;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < len && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let quote = bytes[j];
                    j += 1;
                    let value_start = j;
                    while j < len && bytes[j] != quote {
                        j += 1;
                    }
                    let raw = &html[value_start..j];
                    if j < len {
                        j += 1;
                    }
                    Some(decode_charrefs(raw))
                } else {
                    let value_start = j;
                    while j < len && !bytes[j].is_ascii_whitespace() && bytes[j] != b'>' {
                        j += 1;
                    }
                    Some(decode_charrefs(&html[value_start..j]))
                }
            } else {
                // A valueless attribute: `None`, which `or ""` turns into "".
                None
            };
            attrs.push((name, value));
        }

        if closing {
            self.handle_endtag(&tag);
        } else {
            self.handle_starttag(&tag, &attrs);
            // `handle_startendtag`'s default: start, then end.
            if self_closing {
                self.handle_endtag(&tag);
            }
        }
        j
    }
}

// ---------------------------------------------------------------------------
// Small tokenizer helpers
// ---------------------------------------------------------------------------

/// `attrs.get(name, "")` with a valueless attribute treated as `""`.
fn attribute<'a>(attrs: &'a [(String, Option<String>)], name: &str) -> &'a str {
    attrs
        .iter()
        .find(|(k, _)| k == name)
        .and_then(|(_, v)| v.as_deref())
        .unwrap_or("")
}

/// The merged declarations for an element's `class` attribute.
///
/// Later classes override earlier ones, as `style.update(...)` did.
fn class_style(
    attrs: &[(String, Option<String>)],
    class_styles: &HashMap<String, ClassStyle>,
) -> ClassStyle {
    let mut style = ClassStyle::new();
    for cls in attribute(attrs, "class").split_whitespace() {
        if let Some(rules) = class_styles.get(cls) {
            style.extend(rules.clone());
        }
    }
    style
}

/// `float(re.match(r"[\d.]+", font_size).group(0))` when it ends in `em`,
/// else `1.0`. A missing match or a bad float is `1.0`.
fn em_size(font_size: &str) -> f64 {
    if !font_size.ends_with("em") {
        return 1.0;
    }
    leading_float(font_size).unwrap_or(1.0)
}

/// The same, for `<big>`/`<small>`: the `em` value when given, else `default`.
fn em_scale(font_size: &str, default: f64) -> f64 {
    if !font_size.ends_with("em") {
        return default;
    }
    leading_float(font_size).unwrap_or(default)
}

/// `re.match(r"[\d.]+", text)` parsed as a float, or `None`.
///
/// CSS numbers are ASCII, so a non-ASCII digit (a Persian `۱`) reads as no
/// number — where Python's `float()` would have accepted it.
fn leading_float(text: &str) -> Option<f64> {
    let end = text
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(text.len());
    if end == 0 {
        return None;
    }
    text[..end].parse().ok()
}

/// `" ".join(text.split())` — every whitespace run, including NBSP, collapses
/// to a single space.
fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

// ---------------------------------------------------------------------------
// The public rendering / matching API
// ---------------------------------------------------------------------------

/// `_epub_render_blocks` (L5416): blocks → markdown, one blank line apart.
///
/// Headings lose their emphasis markers and gain `## `; quotes gain `> `.
/// Captions, footnotes and lists are emitted plain — unlike the PDF renderer,
/// which marks those up too.
pub fn render_blocks(blocks: &[EpubBlock]) -> String {
    let mut out: Vec<String> = Vec::new();
    for block in blocks {
        let text = block.text.trim();
        if text.is_empty() {
            continue;
        }
        if block.kind == LineKind::Heading {
            // `replace_all`, not `replace`: the pattern is an alternation that
            // can match twice, and `Regex::replace` stops after the first.
            out.push(format!("## {}", EDGE_STARS_RE.replace_all(text, "")));
        } else if block.kind == LineKind::Quote {
            out.push(format!("> {text}"));
        } else {
            out.push(text.to_string());
        }
    }
    out.join("\n\n")
}

/// `_word_set` (L5548): the case-folded word keys of a text.
///
/// A [`BTreeSet`] rather than Python's `set` so the intersection size the
/// matcher below counts is deterministic.
pub fn word_set(text: &str) -> BTreeSet<String> {
    WORD_RE
        .find_iter(&text.to_lowercase())
        .map(|m| m.as_str().to_string())
        .collect()
}

/// Match a rendered page's plain text against the native EPUB blocks
/// (`epub_text_for_page`, L5552).
///
/// Only a window whose coverage, precision and length are all close to the
/// page's is returned, so a page's text never picks up its neighbour's.
pub fn epub_text_for_page(path: impl AsRef<Path>, page_plain: &str) -> Option<String> {
    let doc = EpubDocument::open(path)?;
    epub_text_for_page_from(&doc, page_plain)
}

/// The pure half of [`epub_text_for_page`], for a document already in hand.
pub fn epub_text_for_page_from(doc: &EpubDocument, page_plain: &str) -> Option<String> {
    if page_plain.trim().is_empty() {
        return None;
    }
    let page_words = word_set(page_plain);
    if page_words.len() < 30 {
        return None;
    }
    let page_len = page_plain.chars().count();
    let blocks = &doc.blocks;
    let block_words: Vec<BTreeSet<String>> = blocks.iter().map(|b| word_set(&b.text)).collect();
    let block_chars: Vec<usize> = blocks.iter().map(|b| b.text.chars().count()).collect();

    // `(score, start, end)` of the best window.
    let mut best: Option<(f64, usize, usize)> = None;
    for start in 0..blocks.len() {
        let mut covered: BTreeSet<String> = BTreeSet::new();
        let mut chars = 0usize;
        for end in start..(start + 40).min(blocks.len()) {
            covered.extend(block_words[end].iter().cloned());
            chars += block_chars[end];
            let shared = covered.iter().filter(|w| page_words.contains(*w)).count();
            let coverage = shared as f64 / page_words.len() as f64;
            let precision = shared as f64 / covered.len().max(1) as f64;
            let ratio = chars as f64 / page_len.max(1) as f64;
            if coverage >= 0.88 && precision >= 0.86 && (0.75..=1.12).contains(&ratio) {
                let score = coverage * 2.0 + precision - (1.0 - ratio).abs() * 0.3;
                if best.is_none_or(|current| score > current.0) {
                    best = Some((score, start, end));
                }
            }
            if chars as f64 > page_len as f64 * 1.6 {
                break;
            }
        }
    }
    let (_score, start, end) = best?;
    Some(render_blocks(&blocks[start..=end]))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Write};
    use zip::write::{FileOptions, ZipWriter};

    /// Parse `html` and return the blocks.
    fn blocks_of(html: &str) -> Vec<EpubBlock> {
        let mut parser = XhtmlBlocks::new(HashMap::new());
        parser.feed(html);
        parser.finish();
        parser.blocks().to_vec()
    }

    /// Parse `html` with `class_styles` and return the blocks.
    fn blocks_of_with(html: &str, class_styles: &[(&str, &[(&str, &str)])]) -> Vec<EpubBlock> {
        let mut styles: HashMap<String, ClassStyle> = HashMap::new();
        for (class, decls) in class_styles {
            let mut props = ClassStyle::new();
            for (key, value) in *decls {
                props.insert(key.to_string(), value.to_string());
            }
            styles.insert(class.to_string(), props);
        }
        let mut parser = XhtmlBlocks::new(styles);
        parser.feed(html);
        parser.finish();
        parser.blocks().to_vec()
    }

    fn kinds(blocks: &[EpubBlock]) -> Vec<LineKind> {
        blocks.iter().map(|b| b.kind).collect()
    }

    fn texts(blocks: &[EpubBlock]) -> Vec<&str> {
        blocks.iter().map(|b| b.text.as_str()).collect()
    }

    // --- emphasis ------------------------------------------------------------

    #[test]
    fn emphasis_markers_become_markdown() {
        let blocks =
            blocks_of("<p>a <em>b</em> and <strong>c</strong> and <b>d</b> and <i>e</i></p>");
        assert_eq!(kinds(&blocks), vec![LineKind::Body]);
        assert_eq!(
            texts(&blocks),
            vec!["a *b* and **c** and **d** and *e*"],
            "em/i wrap in one star, strong/b in two"
        );
    }

    #[test]
    fn span_classes_mark_emphasis() {
        assert_eq!(
            texts(&blocks_of(r#"<p><span class="italic">x</span></p>"#)),
            vec!["*x*"]
        );
        assert_eq!(
            texts(&blocks_of(r#"<p><span class="bold">x</span></p>"#)),
            vec!["**x**"]
        );
        assert_eq!(
            texts(&blocks_of(r#"<p><span class="em">x</span></p>"#)),
            vec!["*x*"],
            "`em` is a shorthand class too"
        );
        // A class whose rules only set font-size leaves no marker at all.
        assert_eq!(
            texts(&blocks_of_with(
                r#"<p><span class="fn">x</span></p>"#,
                &[("fn", &[("font-size", "0.8em")])],
            )),
            vec!["x"]
        );
    }

    #[test]
    fn a_super_span_becomes_a_footnote_marker() {
        // `vertical-align: super` has to come from CSS; the bare class name
        // means nothing without it (Python L5383).
        let blocks = blocks_of_with(
            r#"<p>text<span class="sup">7</span> more</p>"#,
            &[("sup", &[("vertical-align", "super")])],
        );
        assert_eq!(texts(&blocks), vec!["text[^7] more"]);
        // No CSS, no marker: `sup` is not one of the emphasis tags.
        let blocks = blocks_of(r#"<p>text<span class="sup">7</span> more</p>"#);
        assert_eq!(texts(&blocks), vec!["text7 more"]);
        // The `<sup>` *tag* is the other route to a marker.
        let blocks = blocks_of("<p>text<sup>7</sup> more</p>");
        assert_eq!(texts(&blocks), vec!["text[^7] more"]);
    }

    // --- heading promotion ----------------------------------------------------

    #[test]
    fn big_nested_text_promotes_a_paragraph_to_a_heading() {
        let blocks = blocks_of("<p><big><big>Chapter</big></big></p>");
        assert_eq!(
            kinds(&blocks),
            vec![LineKind::Heading],
            "1.2 * 1.2 = 1.44 crosses the 1.3 scale threshold"
        );
        assert_eq!(texts(&blocks), vec!["Chapter"]);
    }

    #[test]
    fn a_fully_bold_short_paragraph_promotes_to_a_heading() {
        let blocks = blocks_of("<p><b>Chapter One</b></p>");
        assert_eq!(kinds(&blocks), vec![LineKind::Heading]);
        // A sentence that merely contains bold does not.
        let blocks = blocks_of("<p><b>a</b> and a long tail of ordinary words</p>");
        assert_eq!(kinds(&blocks), vec![LineKind::Body]);
        // One ending in a full stop *does*, because `endswith((".", ",", ";"))`
        // sees the trailing `*` of the marker, not the sentence's period.
        let blocks = blocks_of("<p><b>Chapter One.</b></p>");
        assert_eq!(
            kinds(&blocks),
            vec![LineKind::Heading],
            "Python's endswith test runs on the marked-up text"
        );
        assert_eq!(texts(&blocks), vec!["**Chapter One.**"]);
    }

    #[test]
    fn class_styles_drive_the_block_kind() {
        let heading = blocks_of_with(
            r#"<p class="t">Title</p>"#,
            &[("t", &[("font-size", "1.5em")])],
        );
        assert_eq!(kinds(&heading), vec![LineKind::Heading]);

        let quote = blocks_of_with(
            r#"<p class="q">text</p>"#,
            &[("q", &[("margin-left", "2em")])],
        );
        assert_eq!(kinds(&quote), vec![LineKind::Quote]);

        let footnote = blocks_of_with(
            r#"<p class="fn">note</p>"#,
            &[("fn", &[("font-size", "0.8em")])],
        );
        assert_eq!(kinds(&footnote), vec![LineKind::Footnote]);

        // A centred bold class is a heading even at body size.
        let centered = blocks_of_with(
            r#"<div class="c">Title</div>"#,
            &[("c", &[("font-weight", "bold"), ("text-align", "center")])],
        );
        assert_eq!(kinds(&centered), vec![LineKind::Heading]);
    }

    // --- kinds from tags -------------------------------------------------------

    #[test]
    fn heading_list_quote_and_caption_tags_set_their_kinds() {
        assert_eq!(kinds(&blocks_of("<h1>One</h1>")), vec![LineKind::Heading]);
        assert_eq!(kinds(&blocks_of("<h3>One</h3>")), vec![LineKind::Heading]);
        assert_eq!(kinds(&blocks_of("<h6>One</h6>")), vec![LineKind::Heading]);
        assert_eq!(
            kinds(&blocks_of("<ul><li>one</li><li>two</li></ul>")),
            vec![LineKind::List, LineKind::List]
        );
        assert_eq!(
            kinds(&blocks_of("<blockquote>q</blockquote>")),
            vec![LineKind::Quote]
        );
        assert_eq!(
            kinds(&blocks_of("<figcaption>c</figcaption>")),
            vec![LineKind::Caption]
        );
        assert_eq!(
            kinds(&blocks_of("<caption>c</caption>")),
            vec![LineKind::Caption]
        );
    }

    #[test]
    fn a_paragraph_inside_a_quote_keeps_the_quote_kind() {
        let blocks = blocks_of("<blockquote><p>q</p></blockquote>");
        assert_eq!(kinds(&blocks), vec![LineKind::Quote]);
        assert_eq!(texts(&blocks), vec!["q"]);
        // The quote's own kind is restored once it closes.
        let blocks = blocks_of("<blockquote><p>q</p></blockquote><p>after</p>");
        assert_eq!(kinds(&blocks), vec![LineKind::Quote, LineKind::Body]);
    }

    // --- skipped content -------------------------------------------------------

    #[test]
    fn nav_and_script_content_is_dropped() {
        let blocks = blocks_of(
            "<nav><a href=\"#x\">Back to text</a></nav><p>real</p>\
             <style>p{color:red}</style><p>also real</p>",
        );
        assert_eq!(texts(&blocks), vec!["real", "also real"]);
    }

    #[test]
    fn a_back_to_text_link_inside_a_paragraph_is_dropped() {
        let blocks = blocks_of(
            r#"<p id="n1">A note about the source. <a href="c1.xhtml">Back to text</a></p>"#,
        );
        assert_eq!(texts(&blocks), vec!["A note about the source."]);
    }

    // --- inline separators -----------------------------------------------------

    #[test]
    fn br_and_table_cells_join_with_the_python_separators() {
        assert_eq!(texts(&blocks_of("<p>a<br/>b</p>")), vec!["a b"]);
        assert_eq!(texts(&blocks_of("<p>a<br>b</p>")), vec!["a b"]);
        assert_eq!(
            texts(&blocks_of("<tr><td>x</td><td>y</td></tr>")),
            vec!["x | y"],
            "a cell separator only appears between cells that hold text"
        );
        // A leading empty cell contributes nothing.
        assert_eq!(texts(&blocks_of("<tr><td></td><td>y</td></tr>")), vec!["y"]);
    }

    // --- note links -------------------------------------------------------------

    #[test]
    fn a_note_link_becomes_a_footnote_marker() {
        assert_eq!(
            texts(&blocks_of(r##"<p>a<a href="#n">78</a>b</p>"##)),
            vec!["a[^78]b"]
        );
        // Only a short number becomes a marker; other link text is kept.
        assert_eq!(
            texts(&blocks_of(r##"<p>a<a href="#n">see</a>b</p>"##)),
            vec!["aseeb"]
        );
        // A link with no fragment is not a note link.
        assert_eq!(
            texts(&blocks_of(r#"<p>a<a href="x.xhtml">78</a>b</p>"#)),
            vec!["a78b"]
        );
        // An already-open `[^` is not doubled: `<sup>` opens the bracket and
        // leaves it open, so the link's digits are appended inside it and the
        // closing `</sup>` supplies the single `]`.
        assert_eq!(
            texts(&blocks_of(r##"<p><sup>7<a href="#n">8</a></sup></p>"##)),
            vec!["[^7[^8]]"],
            "the guard is `rstrip().endswith('[^')`, which the link text does not satisfy"
        );
    }

    #[test]
    fn a_sup_becomes_a_footnote_marker() {
        assert_eq!(
            texts(&blocks_of("<p>text<sup>78</sup> more</p>")),
            vec!["text[^78] more"]
        );
    }

    // --- ids and notes ----------------------------------------------------------

    #[test]
    fn a_block_id_records_a_note() {
        let mut parser = XhtmlBlocks::new(HashMap::new());
        parser.feed(r#"<p id="n1">The note text.</p>"#);
        parser.finish();
        let blocks = parser.blocks().to_vec();
        assert_eq!(blocks[0].id.as_deref(), Some("n1"));
        assert_eq!(
            parser.notes().get("n1").map(String::as_str),
            Some("The note text.")
        );
        // An id-less block records no note.
        let blocks = blocks_of("<p>plain</p>");
        assert_eq!(blocks[0].id, None);
    }

    // --- leniency ---------------------------------------------------------------

    #[test]
    fn comments_doctypes_and_charrefs_are_handled() {
        let blocks =
            blocks_of("<!DOCTYPE html><html><!-- a comment --><body><p>x</p></body></html>");
        assert_eq!(texts(&blocks), vec!["x"]);

        let blocks = blocks_of("<p>a &amp; b &lt;c&gt; &#65;&#x42; &nbsp;d</p>");
        assert_eq!(texts(&blocks), vec!["a & b <c> AB d"]);

        // A `&` that starts no reference stays literal.
        let blocks = blocks_of("<p>a &unknown; b</p>");
        assert_eq!(texts(&blocks), vec!["a &unknown; b"]);
    }

    #[test]
    fn an_unclosed_paragraph_still_flushes() {
        let blocks = blocks_of("<html><body><p>text with no close");
        assert_eq!(kinds(&blocks), vec![LineKind::Body]);
        assert_eq!(texts(&blocks), vec!["text with no close"]);
    }

    #[test]
    fn a_lone_less_than_is_text() {
        let blocks = blocks_of("<p>a < b</p>");
        assert_eq!(texts(&blocks), vec!["a < b"]);
    }

    #[test]
    fn attribute_forms_are_all_accepted() {
        // Single quotes, unquoted values and a valueless attribute.
        let blocks = blocks_of(r#"<p id='n1'>x</p><p id=n2>y</p>"#);
        assert_eq!(texts(&blocks), vec!["x", "y"]);
        assert_eq!(
            blocks.iter().map(|b| b.id.clone()).collect::<Vec<_>>(),
            vec![Some("n1".to_string()), Some("n2".to_string())]
        );
        // `id=""` is present but falsy, so it records no note.
        let mut parser = XhtmlBlocks::new(HashMap::new());
        parser.feed(r#"<p id="">x</p>"#);
        parser.finish();
        assert!(parser.notes().is_empty());
    }

    // --- rendering --------------------------------------------------------------

    #[test]
    fn render_blocks_marks_headings_and_quotes() {
        let blocks = vec![
            EpubBlock {
                kind: LineKind::Heading,
                text: "**Chapter One**".to_string(),
                id: None,
                href: String::new(),
            },
            EpubBlock {
                kind: LineKind::Body,
                text: "Body text.".to_string(),
                id: None,
                href: String::new(),
            },
            EpubBlock {
                kind: LineKind::Quote,
                text: "Quoted words.".to_string(),
                id: None,
                href: String::new(),
            },
            EpubBlock {
                kind: LineKind::List,
                text: "a list item".to_string(),
                id: None,
                href: String::new(),
            },
            EpubBlock {
                kind: LineKind::Body,
                text: "   ".to_string(),
                id: None,
                href: String::new(),
            },
        ];
        assert_eq!(
            render_blocks(&blocks),
            "## Chapter One\n\nBody text.\n\n> Quoted words.\n\na list item",
            "blank blocks are dropped and a list is emitted plain"
        );
    }

    #[test]
    fn parse_css_reads_class_declarations() {
        let css = ".quote { margin-left: 2em; font-style: italic; }\n\
                   .fn { font-size: 0.8em }\n\
                   /* a comment */ .other{color:red}\n";
        let styles = parse_css(css);
        assert_eq!(styles["quote"]["margin-left"], "2em");
        assert_eq!(styles["quote"]["font-style"], "italic");
        assert_eq!(styles["fn"]["font-size"], "0.8em");
        assert_eq!(styles["other"]["color"], "red");
        assert_eq!(styles.len(), 3);

        // A repeated class replaces rather than merges, and later wins.
        let styles = parse_css(".a{x:1}.a{y:2}");
        assert_eq!(styles.len(), 1);
        assert_eq!(styles["a"].len(), 1);
        assert_eq!(styles["a"]["y"], "2");
    }

    // --- matching ---------------------------------------------------------------

    /// `n` synthetic words `word0 .. word{n-1}`, joined by single spaces.
    fn filler(n: usize) -> String {
        (0..n)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn block(kind: LineKind, text: &str) -> EpubBlock {
        EpubBlock {
            kind,
            text: text.to_string(),
            id: None,
            href: String::new(),
        }
    }

    fn doc_with(blocks: Vec<EpubBlock>) -> EpubDocument {
        EpubDocument {
            title: String::new(),
            author: String::new(),
            toc: Vec::new(),
            blocks,
            notes: HashMap::new(),
            headings: Vec::new(),
        }
    }

    #[test]
    fn a_page_needs_thirty_words_before_it_is_matched() {
        let doc = doc_with(vec![block(LineKind::Body, &filler(40))]);
        assert!(epub_text_for_page_from(&doc, &filler(10)).is_none());
        assert!(epub_text_for_page_from(&doc, "   ").is_none());
        assert!(epub_text_for_page_from(&doc, "").is_none());
        assert_eq!(word_set("Abc, def'gh 123!").len(), 3);
        assert!(word_set("").is_empty());
    }

    /// `n` synthetic words `other0 .. other{n-1}`.
    fn other_fill(n: usize) -> String {
        (0..n)
            .map(|i| format!("other{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn a_covering_window_is_selected() {
        let doc = doc_with(vec![
            block(LineKind::Heading, "Chapter One"),
            block(LineKind::Body, &filler(20)),
            block(LineKind::Body, &other_fill(20)),
        ]);
        // The page holds exactly blocks 2 and 3's words and nothing else.
        let page = format!("{} {}", filler(20), other_fill(20));
        let matched = epub_text_for_page_from(&doc, &page).expect("a match");
        assert!(matched.starts_with(&filler(20)), "{matched}");
        assert!(matched.ends_with(&other_fill(20)), "{matched}");
        assert_eq!(
            matched.matches('\n').count(),
            2,
            "one blank line between blocks"
        );
        // The heading block is *not* in the window: it holds no page word, so
        // adding it would drop precision below 0.86.
        assert!(!matched.contains("Chapter"), "{matched}");
    }

    #[test]
    fn an_overlong_window_is_rejected() {
        // One block of 60 words against a 30-word page: ratio 2.0.
        let doc = doc_with(vec![block(LineKind::Body, &filler(60))]);
        assert!(epub_text_for_page_from(&doc, &filler(30)).is_none());
    }

    #[test]
    fn a_window_with_stray_words_loses_on_precision() {
        // 20 matching words plus 20 unrelated ones: precision 0.5.
        let doc = doc_with(vec![block(
            LineKind::Body,
            &format!("{} {}", filler(20), other_fill(20)),
        )]);
        assert!(epub_text_for_page_from(&doc, &filler(20)).is_none());
    }

    #[test]
    fn the_best_of_several_windows_wins() {
        let doc = doc_with(vec![
            block(LineKind::Body, &filler(10)),
            block(LineKind::Body, &other_fill(20)),
            block(LineKind::Body, &filler(10)),
        ]);
        let page = format!("{} {}", filler(10), other_fill(20));
        let matched = epub_text_for_page_from(&doc, &page).expect("a match");
        // Two windows tie exactly: `0..=1` and `1..=2` both cover every page
        // word with no stray words, and both have ratio 0.995. Python's
        // `score > best[0]` is strict, so the *first* one wins.
        assert!(matched.starts_with(&filler(10)), "{matched}");
        assert!(matched.ends_with(&other_fill(20)), "{matched}");
        assert_eq!(
            matched.matches('\n').count(),
            2,
            "two blocks, one blank line"
        );
    }

    // --- the whole container ------------------------------------------------------

    const CONTAINER: &str = "<?xml version=\"1.0\"?><container xmlns=\"urn:oasis:names:tc:opendocument:xmlns:container\"><rootfiles><rootfile full-path=\"OEBPS/content.opf\"/></rootfiles></container>";

    fn c1_xhtml() -> String {
        "<html><body><h2>Chapter One</h2><p>Body text about <em>atheism</em> \
         and fathers in history and psychology today.<a href=\"notes.xhtml#n1\">1</a> \
         More body follows here for length and words.</p><blockquote><p>Quoted \
         words from another writer about faith and family life.</p></blockquote></body></html>"
            .to_string()
    }

    fn notes_xhtml() -> String {
        "<html><body><h2>Notes</h2><p id=\"n1\">1 A note about the source book \
         and its author. <a href=\"c1.xhtml\">Back to text</a></p></body></html>"
            .to_string()
    }

    fn content_opf() -> String {
        "<?xml version=\"1.0\"?><package xmlns=\"http://www.idpf.org/2007/opf\">\
         <metadata xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:title>Test Book</dc:title>\
         <dc:creator>An Author</dc:creator></metadata><manifest>\
         <item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>\
         <item id=\"c1\" href=\"c1.xhtml\" media-type=\"application/xhtml+xml\"/>\
         <item id=\"notes\" href=\"notes.xhtml\" media-type=\"application/xhtml+xml\"/></manifest>\
         <spine><itemref idref=\"c1\"/><itemref idref=\"notes\"/></spine></package>"
            .to_string()
    }

    /// The EPUB 3 navigation document. `xmlns:epub` must be declared: both
    /// `ET.fromstring` and `roxmltree` reject an unbound prefix, and Python's
    /// `read_xml` turns that into `None` (a skipped nav), so the fixture has
    /// to be valid XML for the TOC pass to run at all.
    pub(super) fn nav_xhtml() -> String {
        "<html><body><nav xmlns:epub=\"http://www.idpf.org/2007/ops\" \
         epub:type=\"toc\"><ol><li><a href=\"c1.xhtml\">Chapter One</a></li>\
         <li><a href=\"notes.xhtml\">Notes</a></li>\
         <li><a href=\"c1.xhtml\">Chapter One</a></li>\
         </ol></nav></body></html>"
            .to_string()
    }

    /// Zip `entries` in memory and read them back.
    fn zip_of(entries: &[(&str, &str)]) -> Cursor<Vec<u8>> {
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        for (name, data) in entries {
            let options: FileOptions<()> = FileOptions::default();
            writer.start_file(*name, options).expect("start_file");
            writer.write_all(data.as_bytes()).expect("write_all");
        }
        writer.finish().expect("finish")
    }

    /// Build the EPUB `tests/test_quality_350.py::_make_epub` used, in memory.
    fn test_epub() -> EpubDocument {
        let entries: Vec<(&str, String)> = vec![
            ("META-INF/container.xml", CONTAINER.to_string()),
            ("OEBPS/content.opf", content_opf()),
            ("OEBPS/nav.xhtml", nav_xhtml()),
            ("OEBPS/c1.xhtml", c1_xhtml()),
            ("OEBPS/notes.xhtml", notes_xhtml()),
            (
                "OEBPS/style.css",
                ".quote { margin-left: 2em; }\n".to_string(),
            ),
        ];
        let borrowed: Vec<(&str, &str)> = entries
            .iter()
            .map(|(name, data)| (*name, data.as_str()))
            .collect();
        EpubDocument::from_zip(zip_of(&borrowed)).expect("the test EPUB parses")
    }

    #[test]
    fn the_container_opf_and_spine_are_read() {
        let doc = test_epub();
        assert_eq!(doc.title, "Test Book");
        assert_eq!(doc.author, "An Author");
        assert_eq!(
            doc.toc,
            vec!["Chapter One".to_string(), "Notes".to_string()]
        );
        assert_eq!(
            doc.headings,
            vec!["Chapter One".to_string(), "Notes".to_string()]
        );
        assert_eq!(
            doc.notes.get("n1").map(String::as_str),
            Some("1 A note about the source book and its author.")
        );
        // Every block knows which archive entry it came from.
        assert!(doc
            .blocks
            .iter()
            .all(|b| b.href == "OEBPS/c1.xhtml" || b.href == "OEBPS/notes.xhtml"));
        // The first block is the `<h2>` heading, not the following paragraph.
        assert_eq!(texts(&doc.blocks), vec![
            "Chapter One",
            "Body text about *atheism* and fathers in history and psychology today.[^1] More body follows here for length and words.",
            "Quoted words from another writer about faith and family life.",
            "Notes",
            "1 A note about the source book and its author."
        ]);
        // The note link became an explicit marker and the navigation link did
        // not contribute text.
        assert!(!texts(&doc.blocks)
            .iter()
            .any(|t| t.contains("Back to text")));
    }

    #[test]
    fn the_rendered_spine_matches_the_python_test() {
        let doc = test_epub();
        let rendered = render_blocks(&doc.blocks);
        assert!(rendered.contains("## Chapter One"), "{rendered}");
        assert!(rendered.contains("*atheism*"), "{rendered}");
        assert!(rendered.contains("today.[^1]"), "{rendered}");
        assert!(rendered.contains("> Quoted words"), "{rendered}");
        assert!(rendered.contains("## Notes"), "{rendered}");
        assert!(!rendered.contains("Back to text"), "{rendered}");
    }

    #[test]
    fn to_native_carries_the_structure() {
        let native = test_epub().to_native();
        assert_eq!(native.title, "Test Book");
        assert_eq!(native.author, "An Author");
        assert_eq!(native.toc.len(), 2);
        assert_eq!(native.headings.len(), 2);
        assert!(native.notes.contains_key("n1"));
    }

    #[test]
    fn a_document_without_blocks_is_none() {
        let entries: Vec<(&str, &str)> = vec![
            ("META-INF/container.xml", CONTAINER),
            (
                "OEBPS/content.opf",
                "<?xml version=\"1.0\"?><package><manifest/><spine/></package>",
            ),
        ];
        assert!(EpubDocument::from_zip(zip_of(&entries)).is_none());
    }

    #[test]
    fn an_unreadable_container_falls_back_to_the_first_opf() {
        // No container.xml at all: the `.opf` entry is used instead.
        let entries: Vec<(&str, &str)> = vec![
            (
                "book.opf",
                "<?xml version=\"1.0\"?><package><manifest><item id=\"c\" href=\"c.xhtml\" \
                 media-type=\"application/xhtml+xml\"/></manifest><spine><itemref idref=\"c\"/>
                 </spine></package>",
            ),
            ("c.xhtml", "<html><body><p>Body text.</p></body></html>"),
        ];
        let doc = EpubDocument::from_zip(zip_of(&entries)).expect("the fallback OPF is used");
        assert_eq!(doc.title, "");
        assert_eq!(texts(&doc.blocks), vec!["Body text."]);
    }

    #[test]
    fn a_non_html_spine_entry_is_skipped() {
        let entries: Vec<(&str, &str)> = vec![
            ("META-INF/container.xml", CONTAINER),
            (
                "OEBPS/content.opf",
                "<?xml version=\"1.0\"?><package><metadata><dc:title \
                 xmlns:dc=\"http://purl.org/dc/elements/1.1/\">T</dc:title></metadata>
                 <manifest><item id=\"img\" href=\"cover.png\" media-type=\"image/png\"/>
                 <item id=\"c\" href=\"c.xhtml\" media-type=\"application/xhtml+xml\"/></manifest>
                 <spine><itemref idref=\"img\"/><itemref idref=\"c\"/></spine></package>",
            ),
            ("OEBPS/c.xhtml", "<html><body><p>Kept.</p></body></html>"),
        ];
        let doc = EpubDocument::from_zip(zip_of(&entries)).expect("parses");
        assert_eq!(texts(&doc.blocks), vec!["Kept."]);
    }

    #[test]
    fn the_cache_reuses_one_parse() {
        epub_cache_clear();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("book.epub");
        let entries: Vec<(&str, String)> = vec![
            ("META-INF/container.xml", CONTAINER.to_string()),
            ("OEBPS/content.opf", content_opf()),
            ("OEBPS/c1.xhtml", c1_xhtml()),
        ];
        let borrowed: Vec<(&str, &str)> = entries
            .iter()
            .map(|(name, data)| (*name, data.as_str()))
            .collect();
        std::fs::write(&path, zip_of(&borrowed).into_inner()).expect("write");

        let first = EpubDocument::open(&path).expect("open");
        let second = EpubDocument::open(&path).expect("open again");
        assert!(Arc::ptr_eq(&first, &second), "the cached Arc is reused");

        // An EPUB that is not a zip at all yields `None`, and is not cached.
        let bad = dir.path().join("bad.epub");
        std::fs::write(&bad, b"not a zip").expect("write");
        assert!(EpubDocument::open(&bad).is_none());
        assert!(EpubDocument::open(dir.path().join("missing.epub")).is_none());
        epub_cache_clear();
    }

    #[test]
    fn path_joining_matches_posixpath() {
        assert_eq!(join_norm("OEBPS", "c1.xhtml"), "OEBPS/c1.xhtml");
        assert_eq!(join_norm("", "c.xhtml"), "c.xhtml");
        assert_eq!(join_norm("OEBPS", "../text/c.xhtml"), "text/c.xhtml");
        assert_eq!(join_norm("OEBPS", "a/./b"), "OEBPS/a/b");
        assert_eq!(join_norm("OEBPS", "/absolute.xhtml"), "/absolute.xhtml");
        // `normpath` pops unconditionally and only *keeps* a leading `..`:
        // `a/../../b` is `../b`, not `..`.
        assert_eq!(join_norm("a/../..", "b"), "../b");
        assert_eq!(join_norm("OEBPS", "../.."), "..");
        assert_eq!(join_norm("OEBPS", ".."), ".");
        assert_eq!(join_norm("", ".."), "..");
        assert_eq!(join_norm("..", "b"), "../b");
        assert_eq!(join_norm("OEBPS", "../../b"), "../b");
        assert_eq!(
            resolve_href("OEBPS", &["OEBPS/c1.xhtml".to_string()], "c1.xhtml"),
            "OEBPS/c1.xhtml"
        );
        assert_eq!(
            resolve_href("OEBPS", &["OEBPS/c1.xhtml".to_string()], "c1.xhtml#n1"),
            "OEBPS/c1.xhtml"
        );
        assert_eq!(resolve_href("OEBPS", &[], "c1.xhtml"), "c1.xhtml");
        assert_eq!(url_unquote("a%20b%C3%A9"), "a b\u{E9}");
    }
}
