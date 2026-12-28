//! `kaman-core` — the Qt-free core of Kaman AI Translator.
//!
//! Rust rebuild of `kaman_core.py`, minus the Aether/Psiphon tunnel
//! subsystem. Everything here is headless: no GUI, no async runtime, no
//! windowing. The GUI (`kaman-app`) owns worker threads and calls into this
//! crate; the CLI (`kaman-cli`) drives a whole book from the command line.
//!
//! Concurrency contract: the crate is synchronous. Parallel sections are
//! capped at [`config::MAX_PARALLEL_REQUESTS`] by the caller (a semaphore
//! plus `std::thread::scope`), mirroring the Python
//! `BoundedSemaphore(3)` design.

pub mod chunking;
pub mod cleanup;
pub mod config;
pub mod context;
pub mod directions;
pub mod engines;
pub mod error;
pub mod export;
pub mod extract;
pub mod glossary;
pub mod i18n;
pub mod jobs;
pub mod jsonutil;
pub mod page;
pub mod qc;
pub mod secrets;
pub mod structure;
pub mod translate;
pub mod types;
pub mod verify;

pub use config::{Config, Paths};
pub use error::{Error, Result};
pub use types::{Lang, PageRoute, QualityMode};
mod _regexprobe;
