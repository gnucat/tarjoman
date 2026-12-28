//! Recognisable translation errors.
//!
//! Mirrors the Python exception hierarchy in `kaman_core.py`:
//! `TranslationError` / `QuotaExhaustedError` / `TransientServerError` /
//! `CancelledError`. The distinction is what drives control flow in the
//! page pipeline: quota stops the book, transient means "split the section
//! in half and retry", cancelled means "the user pressed stop".

/// The error type used across `tarjoman-core`.
#[derive(Debug, Clone, thiserror::Error)]
pub enum Error {
    /// Generic failure carrying a localised (fa/en/ar) message.
    #[error("{0}")]
    Message(String),

    /// Quota / rate limit exhausted — the book should pause, not retry.
    #[error("{0}")]
    Quota(String),

    /// Transient upstream failure (500/502/503/504, dropped stream).
    /// The caller halves the section and retries.
    #[error("{message}")]
    Transient {
        message: String,
        /// HTTP status code, when the failure came from a response.
        code: Option<u16>,
    },

    /// The user cancelled the operation.
    #[error("cancelled")]
    Cancelled,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Wrap a plain message (the `TranslationError` case).
    pub fn msg<S: Into<String>>(message: S) -> Self {
        Error::Message(message.into())
    }

    pub fn quota<S: Into<String>>(message: S) -> Self {
        Error::Quota(message.into())
    }

    pub fn transient(message: impl Into<String>, code: Option<u16>) -> Self {
        Error::Transient {
            message: message.into(),
            code,
        }
    }

    /// Convenience: `Error::transient(msg("model_busy"), None)`.
    pub fn transient_msg(message: String) -> Self {
        Error::Transient {
            message,
            code: None,
        }
    }

    pub fn is_quota(&self) -> bool {
        matches!(self, Error::Quota(_))
    }

    pub fn is_transient(&self) -> bool {
        matches!(self, Error::Transient { .. })
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self, Error::Cancelled)
    }

    /// HTTP status code for a [`Error::Transient`], if known.
    pub fn transient_code(&self) -> Option<u16> {
        match self {
            Error::Transient { code, .. } => *code,
            _ => None,
        }
    }

    /// Any HTTP status code carried by this error.
    pub fn status_code(&self) -> Option<u16> {
        self.transient_code()
    }

    /// The human-readable message (empty for [`Error::Cancelled`]).
    pub fn message(&self) -> &str {
        match self {
            Error::Message(m) | Error::Quota(m) => m,
            Error::Transient { message, .. } => message,
            Error::Cancelled => "",
        }
    }

    /// Own the message, avoiding a clone at the call site.
    pub fn into_message(self) -> String {
        match self {
            Error::Message(m) | Error::Quota(m) => m,
            Error::Transient { message, .. } => message,
            Error::Cancelled => String::new(),
        }
    }
}

impl From<String> for Error {
    fn from(value: String) -> Self {
        Error::Message(value)
    }
}

impl From<&str> for Error {
    fn from(value: &str) -> Self {
        Error::Message(value.to_string())
    }
}

impl Error {
    /// Build a transient error from an HTTP status + body, matching the
    /// Python `_HTTPStatusError` decision point in `generate()`.
    pub fn from_http(code: u16, body: &str) -> Self {
        match code {
            429 => Error::Quota(body.to_string()),
            500 | 502 | 503 | 504 => Error::transient(body.to_string(), Some(code)),
            _ => Error::Message(format!("HTTP {code}: {body}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification() {
        assert!(Error::quota("q").is_quota());
        assert!(!Error::quota("q").is_transient());
        let t = Error::transient("busy", Some(504));
        assert!(t.is_transient());
        assert_eq!(t.transient_code(), Some(504));
        assert!(Error::Cancelled.is_cancelled());
        assert_eq!(Error::Cancelled.message(), "");
    }

    #[test]
    fn http_status_mapping() {
        assert!(Error::from_http(429, "quota").is_quota());
        let t = Error::from_http(504, "busy");
        assert!(t.is_transient());
        assert_eq!(t.transient_code(), Some(504));
        let m = Error::from_http(404, "nope");
        assert!(!m.is_transient() && !m.is_quota());
    }

    #[test]
    fn message_accessors() {
        let e = Error::msg("سلام");
        assert_eq!(e.message(), "سلام");
        assert_eq!(e.clone().into_message(), "سلام");
    }
}
