//! Command-line parsing — hand-rolled, no `clap`.
//!
//! The project's rule is *no dependency without a reason*: the option list
//! is a dozen flags and one positional, which is a `while let` loop, not a
//! derive macro. Everything here is pure — [`Args::parse`] returns a value
//! or a [`Usage`], and [`Args::apply_overrides`] touches a [`Config`] — so
//! the tests drive the whole surface without a process.
//!
//! ## Rules the rest of the crate relies on
//!
//! - **An empty value is not an override.** `--model ""` (and `--model=`)
//!   is a forgotten value, not a deliberate blank, so
//!   [`Args::apply_overrides`] skips it and the stored config wins.
//! - **`--quality` is validated here, not at use.** Only `fast` and `max`
//!   (any case) reach the config; anything else is a parse error, because a
//!   typo'd mode that silently became `max` would cost a whole book.
//! - **`--direction` is checked against the table.** [`directions::get`]
//!   knows all 12 keys; an unknown key is rejected at parse time with a
//!   pointer to `--list-directions` rather than silently falling back.
//! - **`--list-directions` needs no book.** It is the one invocation that
//!   runs without a positional, so a script can discover the keys without
//!   inventing a file.
//! - **`--` ends the options.** A book whose name starts with a dash is
//!   reachable as `tarjoman-cli -- -weird-name.pdf`.
//! - **Every option also accepts `--option=value`.** The inline form is
//!   split on the first `=`; a positional containing `=` stays one piece.

use std::path::PathBuf;
use std::process::ExitCode;

use tarjoman_core::config::Config;
use tarjoman_core::directions;

/// The parsed command line.
#[derive(Debug)]
pub struct Args {
    /// The book to translate — the single positional argument. Empty only
    /// with `--list-directions`, which never reads it.
    pub book: String,
    /// `--config-dir`: the config/job base, overriding the platform default.
    pub config_dir: Option<PathBuf>,
    /// `--start`: first page, 0-based, inclusive. `None` = first page.
    pub start: Option<i64>,
    /// `--end`: last page, inclusive. `None` = last page.
    pub end: Option<i64>,
    /// `--direction`: a direction key, validated against the table.
    pub direction: Option<String>,
    /// `--model`: model override for this run.
    pub model: Option<String>,
    /// `--api-key`: key override for this run.
    pub api_key: Option<String>,
    /// `--quality`: `fast` or `max`, validated and lowercased at parse.
    pub quality: Option<String>,
    /// `--qc`: run the QC review pass per page (fast mode only).
    pub qc: bool,
    /// `--structure`: run the local structure analysis when the job has none.
    pub structure: bool,
    /// `--list-directions`: print the keys and exit.
    pub list_directions: bool,
    /// `--markdown`: write the book as Markdown here when the run finishes.
    pub markdown: Option<PathBuf>,
    /// `--html`: write the book as HTML (with page images) to this directory.
    pub html: Option<PathBuf>,
}

/// What [`Args::parse`] returns instead of an [`Args`].
#[derive(Debug)]
pub enum Usage {
    /// `--help` / `-h`: print [`USAGE_TEXT`], exit `0`.
    Help,
    /// A parse error: one line on stderr, exit `1`.
    Error(String),
}

impl Usage {
    /// Print and become the process's exit code.
    pub fn exit(self) -> ExitCode {
        match self {
            Usage::Help => {
                print!("{USAGE_TEXT}");
                ExitCode::SUCCESS
            }
            Usage::Error(message) => {
                eprintln!("error: {message}");
                eprintln!("run `tarjoman-cli --help` for the option list.");
                ExitCode::FAILURE
            }
        }
    }
}

const USAGE_TEXT: &str = "\
tarjoman-cli — translate a whole book, headless.

usage: tarjoman-cli [OPTION]... BOOK.pdf

Translate every page of BOOK.pdf that is not yet translated, one page at a
time, in order. Progress lives in the job file next to the config, so a run
that stops (quota, Ctrl-C) resumes where it left off.

Options:
  --start N          First page to translate (0-based; default: first page).
  --end N            Last page to translate, inclusive (default: last page).
  --direction KEY    Direction key, e.g. en2fa (see --list-directions).
  --model NAME       Model override for this run.
  --api-key KEY      API key override for this run.
  --quality MODE     fast | max — overrides the stored quality mode.
  --qc               Run the QC review pass on each page (fast mode only).
  --structure        Run the local structure analysis when the job file has
                     none, and use its block for the run.
  --markdown PATH    Write the book as Markdown to PATH when the run ends.
  --html DIR         Write the book as HTML, with page images, to DIR.
  --config-dir DIR   Config/job base directory (default: the platform one).
  --list-directions  Print the 12 direction keys and exit.
  -h, --help         Print this help and exit.

Every option also accepts the --option=value form. An empty value is not an
override: --model \"\" leaves the stored model alone.

Exit codes: 0 finished (including \"nothing to do\"), 1 failure, 2 quota stop.
";

impl Args {
    /// Parse `argv` — the program name excluded, as `std::env::args()` hands
    /// it over after `skip(1)`. Any iterator, so both the real `std::env` and
    /// a test's `vec!` / `array::IntoIter` work without an intermediate
    /// `Vec<String>`.
    pub fn parse<I: IntoIterator<Item = String>>(argv: I) -> Result<Args, Usage> {
        let mut argv = argv.into_iter();
        let mut args = Args {
            book: String::new(),
            config_dir: None,
            start: None,
            end: None,
            direction: None,
            model: None,
            api_key: None,
            quality: None,
            qc: false,
            structure: false,
            list_directions: false,
            markdown: None,
            html: None,
        };
        let mut have_book = false;
        let mut positional_only = false;

        while let Some(arg) = argv.next() {
            if positional_only {
                if have_book {
                    return Err(Usage::Error(format!("unexpected argument: {arg}")));
                }
                args.book = arg;
                have_book = true;
                continue;
            }
            if arg == "--" {
                positional_only = true;
                continue;
            }

            // `--flag=value` splits into (flag, inline value); a bare flag
            // takes its value from the next argument — even when that looks
            // like an option (`--start -3` is a negative page, clamped later).
            let (flag, inline) = match arg.split_once('=') {
                Some((flag, value)) => (flag, Some(value.to_string())),
                None => (arg.as_str(), None),
            };

            match flag {
                "-h" | "--help" if inline.is_none() => return Err(Usage::Help),
                "--list-directions" if inline.is_none() => {
                    args.list_directions = true;
                    continue;
                }
                "--qc" if inline.is_none() => {
                    args.qc = true;
                    continue;
                }
                "--structure" if inline.is_none() => {
                    args.structure = true;
                    continue;
                }
                "--config-dir" => args.config_dir = path(take_value(&mut argv, flag, inline)?),
                "--start" => args.start = Some(number(flag, take_value(&mut argv, flag, inline)?)?),
                "--end" => args.end = Some(number(flag, take_value(&mut argv, flag, inline)?)?),
                "--direction" => {
                    args.direction = Some(direction(flag, take_value(&mut argv, flag, inline)?)?)
                }
                "--model" => args.model = Some(take_value(&mut argv, flag, inline)?),
                "--api-key" => args.api_key = Some(take_value(&mut argv, flag, inline)?),
                "--quality" => {
                    args.quality = Some(quality(flag, take_value(&mut argv, flag, inline)?)?)
                }
                "--markdown" => args.markdown = path(take_value(&mut argv, flag, inline)?),
                "--html" => args.html = path(take_value(&mut argv, flag, inline)?),
                // A bare `-` is a positional; anything else starting with a
                // dash is an option this binary does not know.
                _ if flag.len() > 1 && flag.starts_with('-') => {
                    return Err(Usage::Error(format!("unknown option: {flag}")));
                }
                _ => {
                    if have_book {
                        return Err(Usage::Error(format!("unexpected argument: {arg}")));
                    }
                    args.book = arg;
                    have_book = true;
                }
            }
        }

        if !have_book && !args.list_directions {
            return Err(Usage::Error("a book path is required".to_string()));
        }
        Ok(args)
    }

    /// Apply the command line's overrides to a stored config — the CLI never
    /// writes the config file back, so this is run-local only.
    ///
    /// An empty (or whitespace-only) value is *not* an override: `--model ""`
    /// leaves the stored model alone, because an empty field in a shell is
    /// almost always a forgotten value, not a deliberate blank.
    pub fn apply_overrides(&self, config: &mut Config) {
        if let Some(value) = override_value(&self.direction) {
            config.direction = value.to_string();
        }
        if let Some(value) = override_value(&self.model) {
            config.model = value.to_string();
        }
        if let Some(value) = override_value(&self.api_key) {
            config.api_key = value.to_string();
        }
        if let Some(value) = &self.quality {
            // Already validated and lowercased by `parse`.
            config.quality_mode = value.clone();
        }
    }
}

/// The value of a `--flag value` or `--flag=value` option.
fn take_value<I: Iterator<Item = String>>(
    argv: &mut I,
    flag: &str,
    inline: Option<String>,
) -> Result<String, Usage> {
    match inline {
        Some(value) => Ok(value),
        None => argv
            .next()
            .ok_or_else(|| Usage::Error(format!("{flag} needs a value"))),
    }
}

fn number(flag: &str, value: String) -> Result<i64, Usage> {
    value.trim().parse::<i64>().map_err(|_| {
        Usage::Error(format!(
            "{flag} needs a page number, got {:?}",
            value.trim()
        ))
    })
}

/// A direction key, validated against the 12-entry table. Empty is allowed
/// through — `apply_overrides` treats it as "no override".
fn direction(flag: &str, value: String) -> Result<String, Usage> {
    let key = value.trim();
    if key.is_empty() {
        return Ok(String::new());
    }
    if directions::get(key).is_none() {
        return Err(Usage::Error(format!(
            "{flag}: unknown direction {:?} — run --list-directions",
            key
        )));
    }
    Ok(key.to_string())
}

fn quality(flag: &str, value: String) -> Result<String, Usage> {
    let mode = value.trim().to_ascii_lowercase();
    match mode.as_str() {
        "fast" | "max" => Ok(mode),
        _ => Err(Usage::Error(format!(
            "{flag}: expected fast or max, got {:?}",
            value.trim()
        ))),
    }
}

/// An empty path is not a path — it stays `None` rather than becoming a
/// `PathBuf` that would fail at write time.
fn path(value: String) -> Option<PathBuf> {
    if value.trim().is_empty() {
        None
    } else {
        Some(PathBuf::from(value))
    }
}

fn override_value(value: &Option<String>) -> Option<&str> {
    value.as_deref().map(str::trim).filter(|v| !v.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(values: &[&str]) -> Result<Args, Usage> {
        Args::parse(values.iter().map(|v| v.to_string()))
    }

    fn ok(values: &[&str]) -> Args {
        parse(values).expect("parse")
    }

    #[test]
    fn the_inline_form_matches_the_spaced_one() {
        assert_eq!(ok(&["b.pdf", "--model=m"]).model.as_deref(), Some("m"));
        assert_eq!(ok(&["b.pdf", "--model", "m"]).model.as_deref(), Some("m"));
        assert_eq!(ok(&["b.pdf", "--start=3"]).start, Some(3));
        assert_eq!(ok(&["b.pdf", "--start", "3"]).start, Some(3));
    }

    #[test]
    fn a_bad_value_is_an_error() {
        assert!(matches!(parse(&["b.pdf", "--model"]), Err(Usage::Error(_))));
        assert!(matches!(
            parse(&["b.pdf", "--start", "abc"]),
            Err(Usage::Error(_))
        ));
        assert!(matches!(
            parse(&["b.pdf", "--quality", "turbo"]),
            Err(Usage::Error(_))
        ));
        assert!(matches!(
            parse(&["b.pdf", "--direction", "xx2yy"]),
            Err(Usage::Error(_))
        ));
        assert!(matches!(parse(&["b.pdf", "--nope"]), Err(Usage::Error(_))));
    }

    #[test]
    fn the_book_is_required_unless_listing_directions() {
        assert!(matches!(parse(&[]), Err(Usage::Error(_))));
        assert!(ok(&["--list-directions"]).list_directions);
        assert!(ok(&["--list-directions"]).book.is_empty());
        // Two positionals: the second is unexpected, not a second book.
        assert!(matches!(parse(&["a.pdf", "b.pdf"]), Err(Usage::Error(_))));
    }

    #[test]
    fn quality_is_lowercased_and_direction_is_trimmed() {
        assert_eq!(
            ok(&["b.pdf", "--quality", "FAST"]).quality.as_deref(),
            Some("fast")
        );
        assert_eq!(
            ok(&["b.pdf", "--direction", " fa2en "])
                .direction
                .as_deref(),
            Some("fa2en")
        );
    }

    #[test]
    fn the_double_dash_protects_a_dashed_book_name() {
        assert_eq!(ok(&["--", "-weird.pdf"]).book, "-weird.pdf");
    }

    #[test]
    fn an_empty_path_is_not_a_path() {
        assert_eq!(ok(&["b.pdf", "--markdown", ""]).markdown, None);
        assert_eq!(ok(&["b.pdf", "--config-dir", ""]).config_dir, None);
    }
}
