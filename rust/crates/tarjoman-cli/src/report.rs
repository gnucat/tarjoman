//! The run's report — plain, language-neutral lines on stdout.
//!
//! Page numbers and counts, never localized prose: the core's i18n table
//! carries engine and error messages (the `wk_*` status strings live in the
//! GUI's generated `strings.rs`), and a tool run from CI should not depend
//! on the UI language for its own reports. Errors keep their localized
//! message, because that is the message the user would have seen in the GUI.
//!
//! Every method prints one line and returns nothing: the report is a side
//! effect of the run, and nothing downstream reads it back.

use super::Book;

/// Announces progress on stdout. Constructed once per run with the book.
pub struct Report {
    name: String,
    pages: usize,
}

impl Report {
    /// Remember the book, so [`Report::all_done`] and [`Report::start`] can
    /// header the run with it. Prints nothing yet — a run that dies before
    /// either is called leaves no header behind.
    pub fn new(book: &Book) -> Self {
        Self {
            name: book.name.clone(),
            pages: book.pages,
        }
    }

    fn header(&self) {
        println!("book: {} ({} pages)", self.name, self.pages);
    }

    /// The range is already fully translated — the nothing-to-do exit.
    pub fn all_done(&self, start: i64, end: i64) {
        self.header();
        println!("pages {}-{}: all translated, nothing to do", start, end);
    }

    /// The range that will be translated, and how many pages it holds.
    pub fn start(&self, start: i64, end: i64, total: usize) {
        self.header();
        println!("pages {}-{}: translating {} pages", start, end, total);
    }

    /// One chunk of one page finished — `(done, total)` as
    /// [`tarjoman_core::translate::PageHooks::on_progress`] delivers it.
    pub fn chunk(&self, page: i64, done: usize, total: usize) {
        println!("  page {}: chunk {}/{}", page, done, total);
    }

    /// One page finished and saved.
    pub fn page(&self, done: usize, total: usize, page: i64) {
        println!("[{}/{}] page {} saved", done, total, page);
    }

    /// The run stopped on quota — the line exit code 2 comes with.
    pub fn quota(&self, done: usize, message: &str) {
        println!("quota stop after {} pages: {}", done, message);
    }

    /// The run finished: how many pages it translated and how many remain.
    pub fn done(&self, done: usize, remaining: usize) {
        println!("finished: {} translated, {} remaining", done, remaining);
    }
}
