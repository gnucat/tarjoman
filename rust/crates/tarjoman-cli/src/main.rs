//! `tarjoman-cli` — the headless whole-book runner (M4).
//!
//! The Phase-1 gate from RUST-REBUILD-PLAN.md §5: translate a whole book with
//! no GUI, no windowing and no iced. Everything it does is already in
//! [`tarjoman-core`] — [`PdfDoc`], [`JobStore`], `make_engine`,
//! [`translate_page`] — so this crate is argument parsing, a job loop and a
//! report, not new translation logic.
//!
//! ## Why not reuse `tarjoman-app`'s batch worker
//!
//! [`crate`]'s twin lives in `crates/tarjoman-app/src/batch.rs`, and that crate
//! is a **binary** (`[[bin]]` only, no lib target), so nothing in it is
//! importable. Its loop also reports through an iced channel into a
//! `BatchState` the shell draws. Rather than add a lib target to the GUI crate
//! — which would drag iced into the CLI's build for two functions — the loop
//! is reimplemented here against the same core primitives. The two share the
//! *rules* (one page at a time, in order, saved before delivery, the rolling
//! tail from the page before it), not the code.
//!
//! ## The rules it reproduces
//!
//! Mirrors `BatchWorker.run` (L2460) and `_one_page` (L2389) exactly:
//!
//! - **One page at a time, in order** (3.6.18, the owner's rule). The next
//!   page starts only once the current one is translated, **saved** and
//!   reported, so the rolling context comes from the page before it — never
//!   from the start of the run.
//! - **Saved before reported.** `store.set` / `set_context_tail` / `save` all
//!   run before the page is announced, so a run that dies on the next page
//!   leaves the finished page on disk. Re-running resumes from there.
//! - **One engine for the whole run** (3.6.18): the fallback model, the retry
//!   budget and the connection are per-run, and rebuilding per page would throw
//!   the keep-alive away.
//! - **The location retry** (Python's `_call_with_location_retry`, L2429): a
//!   `gemini_location` failure rebuilds the engine once and retries the page.
//! - **The QC pass runs only in fast mode** (L2449): maximum mode already
//!   reviewed inside `translate_page`, and a third request would cost more than
//!   it saves.
//!
//! ## What it deliberately does *not* do
//!
//! - **No pause/resume.** The GUI's three control flags have no user here; the
//!   run either completes, stops on quota, or is killed by Ctrl-C.
//! - **No structure analysis.** `analyze_structure` needs a sample of pages and
//!   a decision about whether to spend a request on it; the CLI takes the
//!   book's *stored* structure (if the GUI analysed it earlier) and otherwise
//!   runs without a structure block. `--structure` opts into the local pass.
//! - **No cost estimate**, no progress bar, no dialog.
//!
//! ## Output
//!
//! Plain, language-neutral lines on stdout — page numbers and counts, not
//! localized prose. The core's i18n table carries engine and error messages
//! (the `wk_*` status strings live in the GUI's generated `strings.rs`), and a
//! tool run from CI should not depend on the UI language for its own reports.
//! Errors keep their localized message, because that is the message the user
//! would have seen in the GUI.
//!
//! Exit codes: `0` finished (including "nothing to do"), `1` a failure,
//! `2` a quota stop — distinct so a CI job can tell "ran out of quota, rerun
//! later" from "broke".

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{json, Value};

use tarjoman_core::config::{Config, Paths};
use tarjoman_core::context::StructureShape;
use tarjoman_core::directions::DIRECTIONS;
use tarjoman_core::engines::make_engine;
use tarjoman_core::export;
use tarjoman_core::extract::pdf::PdfDoc;
use tarjoman_core::extract::PageDict;
use tarjoman_core::jobs::JobStore;
use tarjoman_core::qc;
use tarjoman_core::structure::{analyze_structure, structure_prompt_block, StructureSample};
use tarjoman_core::translate::{translate_page, PageHooks, PageRequest};
use tarjoman_core::Error;

mod args;
mod report;

use args::Args;
use report::Report;

/// How many pages [`Args::structure`] samples for the local analysis pass.
///
/// `AI_STRUCTURE_SAMPLE_PAGES` in `book.rs` — `min(8, total_pages)` in Python's
/// `start_ai_structure_pass` (L5510). Deep passes are expensive, so the sample
/// is capped rather than taking the whole book.
const STRUCTURE_SAMPLE_PAGES: usize = 8;

fn main() -> ExitCode {
    let args = match Args::parse(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(usage) => return usage.exit(),
    };

    // The one invocation that needs no book: a script can list the keys
    // without inventing a file, and the config is never read for it.
    if args.list_directions {
        return list_directions();
    }

    // The config base decides where both the config *and* the job files live,
    // so it is resolved before anything reads either. `--config-dir` wins over
    // the environment, which is what lets a CI job pin a scratch folder.
    let paths = match &args.config_dir {
        Some(dir) => Paths::from_base(dir.clone()),
        None => Paths::default_paths(),
    };

    match run(&args, &paths) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {}", err.message());
            ExitCode::FAILURE
        }
    }
}

/// The whole run. Split from `main` so the tests can drive it without a
/// process, and so every `?` has one place to become an exit code.
fn run(args: &Args, paths: &Paths) -> Result<ExitCode, Error> {
    let mut config = Config::load_at(paths);
    args.apply_overrides(&mut config);

    if let Some(problem) = tarjoman_core::config::validate_config(&config) {
        return Err(Error::msg(problem));
    }

    let book = open_book(&args.book)?;
    let report = Report::new(&book);

    // The job store is keyed on the document's path, exactly as the GUI keys
    // it, so a run here and a run there share one file.
    let mut store = JobStore::open(&args.book, paths);
    if store.switch_direction(&config.direction) {
        let _ = store.save();
    }

    let structure_block = build_structure_block(args, &book, &mut store, &config);

    let (start, end) = resolve_range(args, book.pages);
    let todo = store.missing_pages(start, end);
    if todo.is_empty() {
        report.all_done(start, end);
        return Ok(ExitCode::SUCCESS);
    }
    report.start(start, end, todo.len());

    // One engine for the whole run (L2460's comment): see the module docs.
    let mut engine = make_engine(&config, None)?;
    let doc = PdfDoc::open(&args.book)?;

    let mut context = store.context_tail();
    let mut done = 0usize;

    for &page in &todo {
        match translate_one(
            page,
            &doc,
            &mut store,
            &mut engine,
            args,
            &config,
            structure_block.as_deref(),
            &book,
            &mut context,
            &report,
        ) {
            Ok(()) => {}
            Err(err) if err.is_quota() => {
                report.quota(done, err.message());
                return Ok(ExitCode::from(2));
            }
            Err(err) => return Err(err),
        }
        done += 1;
        report.page(done, todo.len(), page);
    }

    let remaining = store.missing_pages(start, end).len();
    report.done(done, remaining);

    // Exports are opt-in: a run that only wants the job file updated should not
    // spend time rendering page images.
    if args.markdown.is_some() || args.html.is_some() {
        write_exports(args, &store, &doc, &config)?;
    }

    Ok(ExitCode::SUCCESS)
}

/// Open the document just long enough to count its pages and read its name.
///
/// `Book::open` in the GUI also loads the job and switches direction; the CLI
/// does that itself below, because it needs the *count* before it can resolve
/// an unset `--end`.
struct Book {
    path: PathBuf,
    pages: usize,
    name: String,
}

fn open_book(path: impl AsRef<Path>) -> Result<Book, Error> {
    let path = path.as_ref();
    let doc = PdfDoc::open(path)?;
    let pages = doc.page_count()?;
    if pages == 0 {
        return Err(Error::msg(tarjoman_core::i18n::msg("file_no_pages")));
    }
    // `PdfDoc::name` is the file name — but a path with no file-name
    // component yields an empty one, so the fallback chain stays.
    let name = doc.name();
    let name = if name.trim().is_empty() {
        path.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned())
    } else {
        name.to_string()
    };
    Ok(Book {
        path: path.to_path_buf(),
        pages,
        name,
    })
}

/// The structure block for the run — `structure_prompt_block(job.structure)`,
/// the GUI's `PendingBatch::structure_block`.
///
/// `None` when the box is off, when the stored analysis is empty, or when the
/// local pass was asked for and produced nothing. A *stored* analysis is used
/// as-is: re-analysing would spend a request on a book the GUI already did.
fn build_structure_block(
    args: &Args,
    book: &Book,
    store: &mut JobStore,
    config: &Config,
) -> Option<String> {
    if !args.structure && !config.structure_auto {
        return None;
    }
    let value = store.structure().or_else(|| {
        if !args.structure {
            return None;
        }
        let doc = PdfDoc::open(&book.path).ok()?;
        let pages = sample_pages(&doc);
        // The dicts are materialised first so `StructureSample` can point at
        // them; inside the `map` the `Result` would be a temporary.
        let dicts: Vec<Option<PageDict>> = pages.iter().map(|page| page.page_dict().ok()).collect();
        let samples: Vec<StructureSample<'_>> = dicts
            .iter()
            .map(|dict| StructureSample {
                page_dict: dict.as_ref(),
            })
            .collect();
        let toc: Vec<String> = doc.toc().into_iter().map(|entry| entry.title).collect();
        analyze_structure(&samples, &toc, STRUCTURE_SAMPLE_PAGES)
            .map(|local| structure_to_value(&local.to_shape()))
    })?;
    let block = structure_prompt_block(Some(&value));
    if block.trim().is_empty() {
        return None;
    }
    store.set_structure(Some(value));
    let _ = store.save();
    Some(block)
}

/// [`tarjoman_core::structure::LocalStructure::to_shape`] as the job file's
/// JSON — the app's `structure_to_value`, which is `pub(crate)` there and
/// cannot be imported from a binary-only crate.
fn structure_to_value(shape: &StructureShape) -> Value {
    json!({
        "toc": shape.toc,
        "headings": shape.headings,
        "labels": shape.labels,
        "ai_summary": shape.ai_summary,
        "glossary": shape.glossary,
        "names": shape.names,
    })
}

/// The pages [`analyze_structure`] samples — the first
/// [`STRUCTURE_SAMPLE_PAGES`], skipping the ones that fail to load.
fn sample_pages(doc: &PdfDoc) -> Vec<tarjoman_core::extract::pdf::PdfPage> {
    let count = doc.page_count().unwrap_or(0);
    (0..count.min(STRUCTURE_SAMPLE_PAGES))
        .filter_map(|i| doc.page(i).ok())
        .collect()
}

/// The inclusive, 0-based page range — `--start`/`--end`, or the whole book.
///
/// Python's `range_0based()` (L4219) defaulted to the whole book too; the
/// CLI's default is the same, so a bare invocation translates everything that
/// is missing.
fn resolve_range(args: &Args, pages: usize) -> (i64, i64) {
    let last = pages as i64 - 1;
    let start = args.start.unwrap_or(0).clamp(0, last);
    let end = args.end.unwrap_or(last).clamp(0, last);
    (start.min(end), start.max(end))
}

/// `_one_page` (L2389), headless: translate one page, store it, report it.
///
/// The three `PageHooks` the GUI wires are reduced to the one that matters
/// here — `on_progress`, which is what makes a long book show *something*
/// while it runs. `on_partial` (the streaming character count) and
/// `on_requests` are dropped: a terminal has no progress row to feed.
#[allow(clippy::too_many_arguments)]
fn translate_one(
    page: i64,
    doc: &PdfDoc,
    store: &mut JobStore,
    engine: &mut Box<dyn tarjoman_core::engines::Engine>,
    args: &Args,
    config: &Config,
    structure_block: Option<&str>,
    book: &Book,
    context: &mut String,
    report: &Report,
) -> Result<(), Error> {
    let mut pdf_page = doc.page(page as usize)?;

    let source_path = book.path.to_string_lossy().into_owned();
    // `translate_page` *moves* the request and the hooks, and the location
    // retry may run the action twice, so both are rebuilt per attempt — the
    // same reason `batch.rs` rebuilds them inside its closure (L2429).
    let action = |engine: &mut Box<dyn tarjoman_core::engines::Engine>| {
        let request = PageRequest {
            direction: &config.direction,
            structure_block,
            rich_context: "",
            context_tail: context,
            source_path: Some(source_path.as_str()),
        };
        let mut on_progress = |done: usize, total: usize| {
            report.chunk(page, done, total);
        };
        let hooks = PageHooks {
            on_progress: Some(&mut on_progress),
            on_partial: None,
            should_continue: None,
            on_requests: None,
        };
        translate_page(&mut pdf_page, engine, config, request, hooks)
    };

    let translated = location_retry(config, engine, action)?;

    // The QC pass runs **only** in fast mode (L2449): maximum mode already
    // reviewed inside `translate_page`.
    let mut text = translated.text;
    if args.qc && translated.source.is_some() && is_fast(config) {
        let source_text = translated.source.unwrap_or_default();
        let reviewed = {
            let mut generate = |prompt: &str, system: &str| {
                engine.generate(prompt, Some(system), None, false, None)
            };
            qc::review_translation(&mut generate, &source_text, &text, &config.direction)
        };
        text = reviewed;
    }

    // Saved *before* reported (L2493): if the run drops on the next page, this
    // page is still on disk.
    store.set(page, &text);
    *context = translated.context_tail;
    store.set_context_tail(context);
    let _ = store.save();

    Ok(())
}

/// `_call_with_location_retry` (L2429), headless.
///
/// Same reasoning as `book.rs`'s copy: with the tunnel subsystem gone the
/// "fresh route" is the *same* config, so this is a fresh *connection*, not a
/// fresh one. It is kept because the engine still matters — a half-open socket,
/// a stale TLS session or a spent retry budget are all fixed by a new one — and
/// the check costs nothing when it does not apply.
fn location_retry<T>(
    config: &Config,
    engine: &mut Box<dyn tarjoman_core::engines::Engine>,
    mut action: impl FnMut(&mut Box<dyn tarjoman_core::engines::Engine>) -> Result<T, Error>,
) -> Result<T, Error> {
    match action(engine) {
        Ok(value) => Ok(value),
        Err(err) => {
            if err.message() != tarjoman_core::i18n::msg("gemini_location") {
                return Err(err);
            }
            *engine = make_engine(config, None)?;
            action(engine)
        }
    }
}

/// `quality_mode_of(cfg) == "fast"` (L2452).
fn is_fast(config: &Config) -> bool {
    matches!(
        tarjoman_core::verify::quality_mode_of(Some(&config.quality_mode)),
        tarjoman_core::QualityMode::Fast
    )
}

/// `--markdown` / `--html` — the two book exports the GUI's save menu offers.
fn write_exports(
    args: &Args,
    store: &JobStore,
    doc: &PdfDoc,
    config: &Config,
) -> Result<(), Error> {
    if let Some(path) = &args.markdown {
        export::export_markdown(store, doc.name(), path, &config.direction)?;
        eprintln!("wrote {}", path.display());
    }
    if let Some(dir) = &args.html {
        let index = export::export_html(store, doc, doc.name(), dir, &config.direction)?;
        eprintln!("wrote {}", index.display());
    }
    Ok(())
}

/// `--list-directions` — the 12 direction keys, for a script that has to pick
/// one without reading the source.
fn list_directions() -> ExitCode {
    for direction in DIRECTIONS {
        println!(
            "{:<8} {} ({})",
            direction.key, direction.label, direction.key
        );
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Args {
        Args::parse(values.iter().map(|v| v.to_string())).expect("parse")
    }

    #[test]
    fn a_bare_invocation_is_a_whole_book_run() {
        let args = args(&["book.pdf"]);
        assert_eq!(args.book, "book.pdf");
        assert_eq!(args.start, None);
        assert_eq!(args.end, None);
    }

    #[test]
    fn the_range_is_clamped_into_the_book() {
        assert_eq!(resolve_range(&args(&["b.pdf"]), 10), (0, 9));
        // An end past the last page is the last page, not an error.
        assert_eq!(resolve_range(&args(&["b.pdf", "--end", "99"]), 10), (0, 9));
        // A reversed range is read as the span between the two.
        assert_eq!(
            resolve_range(&args(&["b.pdf", "--start", "7", "--end", "2"]), 10),
            (2, 7)
        );
        // Negative pages clamp to the first.
        assert_eq!(
            resolve_range(&args(&["b.pdf", "--start", "-3"]), 10),
            (0, 9)
        );
    }

    #[test]
    fn the_range_defaults_to_the_whole_book() {
        let args = args(&["b.pdf"]);
        assert_eq!(resolve_range(&args, 250), (0, 249));
    }

    #[test]
    fn the_overrides_touch_only_what_they_name() {
        let mut config = Config::default();
        let before = config.clone();
        args(&[
            "b.pdf",
            "--direction",
            "fa2en",
            "--model",
            "m",
            "--api-key",
            "k",
        ])
        .apply_overrides(&mut config);
        assert_eq!(config.direction, "fa2en");
        assert_eq!(config.model, "m");
        assert_eq!(config.api_key, "k");
        // Everything else is the stored config's.
        assert_eq!(config.provider, before.provider);
        assert_eq!(config.chunk_max_chars, before.chunk_max_chars);
    }

    #[test]
    fn an_empty_override_is_not_an_override() {
        let mut config = Config {
            model: "keep-me".to_string(),
            ..Default::default()
        };
        args(&["b.pdf", "--model", ""]).apply_overrides(&mut config);
        assert_eq!(config.model, "keep-me");
    }

    #[test]
    fn quality_mode_accepts_both_words_and_rejects_the_rest() {
        let mut config = Config::default();
        args(&["b.pdf", "--quality", "fast"]).apply_overrides(&mut config);
        assert!(is_fast(&config));
        args(&["b.pdf", "--quality", "max"]).apply_overrides(&mut config);
        assert!(!is_fast(&config));
        // The rejection is at parse time, not at override time.
        assert!(Args::parse(vec![
            "b.pdf".to_string(),
            "--quality".to_string(),
            "turbo".to_string()
        ])
        .is_err());
        // Any `IntoIterator<Item = String>` works: an owned `Vec<String>`,
        // a borrowed array iterator, and the real `std::env::args()` alike.
        assert!(Args::parse(vec!["b.pdf".to_string()]).is_ok());
        assert!(Args::parse(["b.pdf"].map(str::to_string)).is_ok());
        assert!(
            Args::parse(["b.pdf".to_string(), "--start".to_string(), "x".to_string()]).is_err()
        );
    }

    #[test]
    fn the_direction_list_covers_every_key_in_the_table() {
        // The point of `--list-directions` is that a script can pick a key
        // without reading the source, so every key has to be there.
        let mut printed = Vec::new();
        for direction in DIRECTIONS {
            printed.push(direction.key);
        }
        assert_eq!(printed.len(), DIRECTIONS.len());
        for key in &printed {
            assert!(tarjoman_core::directions::get(key).is_some(), "{key}");
        }
    }

    #[test]
    fn the_sample_is_capped_at_eight_pages() {
        assert_eq!(STRUCTURE_SAMPLE_PAGES, 8);
    }

    // -----------------------------------------------------------------------
    // Fixture-level: open a real PDF, count it, and read its structure.
    //
    // Everything above parses arguments and resolves ranges — no PDF is ever
    // opened. These two drive the real MuPDF edge, which is the only part the
    // unit tests cannot reach: `open_book`'s page count and name fallback, and
    // `build_structure_block`'s local-analysis path (`--structure`), which is
    // the one code path nothing else in this crate exercises.
    // -----------------------------------------------------------------------

    /// A small real PDF, written to `dir/<name>`, for the tests in this crate.
    ///
    /// Byte-identical in shape to `tarjoman-app`'s `book::sample_book`, which
    /// in turn mirrors `scripts/mkpdf.py::build`: the xref is what makes
    /// MuPDF read the content streams. Without it the catalog and page tree
    /// still parse — so `page_count()` is right — but every page renders blank
    /// and extracts empty text. A CLI fixture is hand-written for the same
    /// reason rather than adding a mupdf write dependency.
    fn sample_book(dir: &Path, name: &str, pages: usize) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(name);
        let count = pages.max(1);
        let font_obj = 3 + count * 2;

        let mut bodies: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut page_objs: Vec<usize> = Vec::with_capacity(count);
        for page in 0..count {
            let stream = format!(
                "BT /F1 18 Tf 72 700 Td (Chapter {page}: Introduction) Tj \
                 /F1 11 Tf 72 660 Td (This is page {page} of a test book. The quick \
                 brown fox jumps over the lazy dog.) Tj ET"
            );
            let page_obj = 3 + page * 2;
            let content_obj = page_obj + 1;
            page_objs.push(page_obj);
            bodies.push((
                page_obj,
                format!(
                    "<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]\
                     /Resources<</Font<</F1 {font_obj} 0 R>>>>/Contents {content_obj} 0 R>>"
                )
                .into_bytes(),
            ));
            bodies.push((
                content_obj,
                format!(
                    "<</Length {len}>>\nstream\n{stream}\nendstream",
                    len = stream.len()
                )
                .into_bytes(),
            ));
        }
        bodies.push((
            font_obj,
            b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>".to_vec(),
        ));

        let kids = page_objs
            .iter()
            .map(|number| format!("{number} 0 R"))
            .collect::<Vec<_>>()
            .join(" ");
        let pages_dict = format!("<</Type/Pages/Kids[{kids}]/Count {count}>>");

        let mut out: Vec<u8> = b"%PDF-1.4\n".to_vec();
        let mut pos: Vec<usize> = vec![0; font_obj + 1];
        for (number, payload) in &bodies {
            pos[*number] = out.len();
            out.extend_from_slice(format!("{number} 0 obj\n").as_bytes());
            out.extend_from_slice(payload);
            out.extend_from_slice(b"\nendobj\n");
        }
        pos[1] = out.len();
        out.extend_from_slice(b"1 0 obj\n<</Type/Catalog/Pages 2 0 R>>\nendobj\n");
        pos[2] = out.len();
        out.extend_from_slice(format!("2 0 obj\n{pages_dict}\nendobj\n").as_bytes());

        let total = font_obj + 2;
        out.extend_from_slice(format!("xref\n0 {}\n", total + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for number in 1..=total {
            out.extend_from_slice(format!("{number:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<</Size {}/Root 1 0 R>>\nstartxref\n{}\n%%EOF\n",
                total + 1,
                out.len()
            )
            .as_bytes(),
        );

        std::fs::write(&path, out).unwrap();
        path
    }

    /// `open_book` counts the pages and takes the file name from the path.
    #[test]
    fn open_book_counts_pages_and_takes_the_file_name() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = sample_book(dir.path(), "book.pdf", 3);

        let book = open_book(&path).expect("the fixture opens");
        assert_eq!(book.pages, 3);
        assert_eq!(book.name, "book.pdf");
        assert_eq!(book.path, path);
    }

    /// `--structure` runs the local analysis and feeds its result to the
    /// prompt block. A two-page fixture with a `Chapter N:` heading is the
    /// smallest thing `looks_heading` accepts, so the block comes back
    /// non-empty and the job file carries the analysis for the next run.
    #[test]
    fn the_structure_flag_analyses_a_real_book() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = sample_book(dir.path(), "book.pdf", 2);
        let paths = Paths::from_base(dir.path().to_path_buf());
        let config = Config::default();

        let book = open_book(&path).expect("the fixture opens");
        let mut store = JobStore::open(&path, &paths);
        let book_arg = path.to_string_lossy().to_string();
        let parsed = args(&[book_arg.as_str(), "--structure"]);

        // `structure_auto` is on by default, so the block would be built from
        // the *stored* (empty) analysis without `--structure`; with the flag
        // the local pass runs instead.
        assert!(parsed.structure);
        let block = build_structure_block(&parsed, &book, &mut store, &config)
            .expect("the sample pages yield a structure block");
        assert!(!block.trim().is_empty());
        assert!(
            block.contains("BOOK STRUCTURE CONTEXT"),
            "the prompt block names the book: {block}"
        );

        // And it is cached in the job file, so a re-run does not re-analyse.
        let stored = store.structure();
        assert!(stored.is_some(), "the analysis was stored");
        let headings = stored
            .expect("stored")
            .get("headings")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        assert!(
            !headings.is_empty(),
            "`Chapter 0: Introduction` and `Chapter 1: Introduction` are headings"
        );

        // Without the flag and with an empty stored analysis there is no
        // block — the analysis is opt-in unless the config asks for it.
        let off = args(&[book_arg.as_str()]);
        let mut store2 = JobStore::open(&path, &paths);
        store2.set_structure(None);
        assert_eq!(
            build_structure_block(
                &off,
                &book,
                &mut store2,
                &Config {
                    structure_auto: false,
                    ..Config::default()
                }
            ),
            None
        );
    }
}
