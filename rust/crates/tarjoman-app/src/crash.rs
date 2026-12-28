//! The crash guard — RUST-REBUILD-PLAN.md, M3 slice 8. Python's
//! `install_crash_guard` (`translator_app_v3.py` L88-164).
//!
//! PyQt without a custom excepthook kills the whole program on an unhandled
//! exception in a slot: `QMessageLogger::fatal` called from inside a Python
//! handler, the `0xc0000409` signature that recurred six times across
//! 3.6.2–3.6.9 on 2026-12-15. Python's guard answers it with three hooks —
//! `sys.excepthook` (slot errors), `threading.excepthook` (worker errors) and
//! a Qt message handler — every one appending a timestamped line to
//! `crash.log` in the config folder, plus `faulthandler` for the crashes a
//! hook cannot catch. The app stays alive.
//!
//! Rust collapses all four into one: [`std::panic::set_hook`] runs on the
//! thread that panicked, so a single hook covers slot panics and worker
//! panics alike — [`std::thread::current`]'s name tells them apart the way
//! Python's two hooks did. The shell's `update` and view catch the unwind
//! ([`crate::catch_slot`], [`crate::guarded_view`]), so a panicking slot
//! returns to the event loop instead of ending it; that is the "app kept
//! alive" half. This module is the "leave no trace unexplained" half.
//!
//! ## Deviations from Python
//!
//! - Python's `_CRASH_LOG_LOCK` serialized open-then-write. Here the whole
//!   line is built and written with a single `write_all` under `O_APPEND`, so
//!   two threads cannot interleave inside it and no lock is needed.
//! - `PanicHookInfo` carries no traceback, so the source location
//!   (`file:line`) is appended instead, and the payload is downcast to a
//!   string when it is one — `panic!("…")`, `unwrap` and slice indexing all
//!   panic with a string.
//! - There is no Qt message handler: iced emits no Qt-style warnings, so that
//!   hook has no counterpart.

use std::any::Any;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Where [`log`] writes while the shell is running. Set by [`install`] (and by
/// tests through [`set_dir`]); `None` until either runs, in which case a log
/// call is dropped — the app is useful without a crash log, and a panic before
/// the guard is installed has nowhere to write.
static CRASH_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Point the guard at a config folder and install the panic hook. `main` calls
/// this once before the runtime starts, so a panic in `boot` or the first frame
/// still leaves a trace. Calling it again re-points the log and re-installs the
/// hook, which is harmless — Python's `install_crash_guard` docstring says the
/// same ("چند بار صدا زدن بی‌ضرر است", L147).
pub fn install(paths: &tarjoman_core::config::Paths) {
    set_dir(paths.config_dir());
    install_hook();
}

/// Install just the panic hook. Split out so a test can install the hook
/// without dragging a [`tarjoman_core::config::Paths`] along.
pub fn install_hook() {
    std::panic::set_hook(Box::new(|info| {
        log(&panic_text(info));
    }));
}

/// Redirect the guard's log at a folder (tests). Does not touch the hook.
pub fn set_dir(dir: PathBuf) {
    if let Ok(mut guard) = CRASH_DIR.lock() {
        *guard = Some(dir);
    }
}

/// Python's `_log_crash` (L108): one timestamped line appended to the guard's
/// folder, every error swallowed. A missing folder is created — the config
/// folder may not exist yet on a first run.
pub fn log(text: &str) {
    let dir = {
        let guard = CRASH_DIR.lock().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    let Some(dir) = dir else {
        return;
    };
    log_to(&dir, text);
}

/// The writer itself, so a test can pin a folder without touching the global.
pub fn log_to(dir: &Path, text: &str) {
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let path = dir.join("crash.log");
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    else {
        return;
    };
    let line = format!("{} {}\n", timestamp(), text);
    let _ = file.write_all(line.as_bytes());
}

/// Python's `%Y-%m-%d %H:%M:%S` (L115), in *local* time — `time.strftime` is
/// local, and a crash log the owner reads wants their clock, not UTC.
fn timestamp() -> String {
    chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

/// The panic hook's text. Python's two hooks wrote "unhandled exception (app
/// kept alive):" plus a traceback for the main thread, and "unhandled thread
/// exception in {name}:" for workers; the hook runs on the thread that
/// panicked, so `current().name()` tells them apart the same way and one shape
/// covers both.
fn panic_text(info: &std::panic::PanicHookInfo<'_>) -> String {
    let current = std::thread::current();
    let thread = current.name().unwrap_or("main");
    // `PanicHookInfo::location()` is an `Option` — a panic raised without a
    // source position (a hook invoked by hand, or a platform that omits it)
    // has no `file:line` to append.
    match info.location() {
        Some(loc) => format!(
            "unhandled panic in {thread} (app kept alive): {} at {}:{}",
            reason(info.payload()),
            loc.file(),
            loc.line(),
        ),
        None => format!(
            "unhandled panic in {thread} (app kept alive): {}",
            reason(info.payload()),
        ),
    }
}

/// The payload as readable text. `panic!("…")`, `unwrap` and slice indexing
/// all panic with a `&str` or a `String`; a custom payload type has no readable
/// form here, and the literal stands in — the full location is in
/// [`panic_text`], which is what the hook writes, and the worker uses this for
/// the failure text it reports back to the shell.
///
/// The parameter is `&dyn Any`, not `&(dyn Any + Send)`: a `&Box<dyn Any +
/// Send>` deref-coerces to it, whereas the `Send` bound would make the caller's
/// `&payload` a `&&Box<…>` that downcasts the *box* and never reaches the
/// string inside. `Send` is not needed here either — the payload is only ever
/// read, never moved across a thread.
pub fn reason(payload: &dyn Any) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        String::from("panic")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One lock for the tests that move the global log folder: [`set_dir`] and
    /// the panic hook are process-global, and the suite runs in parallel.
    static CRASH_LOCK: Mutex<()> = Mutex::new(());

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        CRASH_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A fresh per-test folder, removed first so "creates its folder" is real.
    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("tarjoman-crash-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn the_crash_log_appends_timestamped_lines_and_creates_its_folder() {
        let _guard = lock();
        let dir = temp_dir("append");
        assert!(!dir.join("crash.log").exists());
        log_to(&dir, "first");
        log_to(&dir, "second");
        let content = std::fs::read_to_string(dir.join("crash.log")).expect("the log exists");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 2, "each call appends exactly one line");
        assert!(lines[0].ends_with(" first"), "{}", lines[0]);
        assert!(lines[1].ends_with(" second"), "{}", lines[1]);
        // The stamp is `%Y-%m-%d %H:%M:%S`: Y-m-d before the message, H:M:S
        // after it.
        let stamp = lines[0].split(" first").next().expect("a stamp");
        assert_eq!(stamp.split('-').count(), 3, "Y-m-d: {stamp}");
        assert_eq!(stamp.split(':').count(), 3, "H:M:S: {stamp}");
    }

    #[test]
    fn the_hook_logs_a_caught_panic_with_payload_and_location() {
        let _guard = lock();
        let dir = temp_dir("hook");
        set_dir(dir.clone());
        install_hook();
        // `catch_unwind` runs the hook even though the panic is caught — the
        // hook fires on the panicking thread either way, which is what lets one
        // hook cover both the shell's slots and its worker threads.
        let caught = std::panic::catch_unwind(|| panic!("boom in the test"));
        assert!(caught.is_err());
        let content = std::fs::read_to_string(dir.join("crash.log")).expect("the log exists");
        assert!(content.contains("boom in the test"), "{content}");
        assert!(content.contains("app kept alive"), "{content}");
        // The location is this test's own file:line.
        assert!(content.contains("crash.rs"), "{content}");
    }

    #[test]
    fn reason_reads_the_payloads_a_rust_panic_actually_carries() {
        let str_payload: Box<dyn Any + Send> = Box::new("a string panic");
        assert_eq!(reason(str_payload.as_ref()), "a string panic");
        let string_payload: Box<dyn Any + Send> = Box::new(String::from("owned"));
        assert_eq!(reason(string_payload.as_ref()), "owned");
        let custom: Box<dyn Any + Send> = Box::new(42u8);
        assert_eq!(
            reason(custom.as_ref()),
            "panic",
            "a non-string payload has no readable form here"
        );
    }
}
