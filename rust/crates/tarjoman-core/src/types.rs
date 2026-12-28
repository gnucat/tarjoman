//! Small shared enums.
//!
//! `QualityMode` selects the two-pass (max) or single-pass (fast) pipeline;
//! `PageRoute` is the outcome of the text-layer health check for a page.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// UI / message language. Mirrors Python's `_UI_LANG` handling:
/// `set_language` accepts only `en` and `ar`, everything else is Persian.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    #[default]
    Fa,
    En,
    Ar,
}

impl Lang {
    pub const ALL: [Lang; 3] = [Lang::Fa, Lang::En, Lang::Ar];

    pub fn as_str(self) -> &'static str {
        match self {
            Lang::Fa => "fa",
            Lang::En => "en",
            Lang::Ar => "ar",
        }
    }

    /// Lenient parse, mirroring Python's `set_language`: only `en`/`ar`
    /// are accepted, anything else becomes Persian.
    pub fn parse(value: &str) -> Self {
        match value.trim() {
            "en" => Lang::En,
            "ar" => Lang::Ar,
            _ => Lang::Fa,
        }
    }

    /// True when text in this language is written right-to-left.
    pub fn is_rtl(self) -> bool {
        matches!(self, Lang::Fa | Lang::Ar)
    }
}

impl fmt::Display for Lang {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Lang {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "fa" => Ok(Lang::Fa),
            "en" => Ok(Lang::En),
            "ar" => Ok(Lang::Ar),
            other => Err(other.to_string()),
        }
    }
}

/// Translation quality mode.
///
/// `max` = two-pass (draft + deterministic QC + targeted review) plus
/// glossary and verification. `fast` = the old single-pass path.
/// Default is `Max` because the user asked for maximum quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum QualityMode {
    #[default]
    Max,
    Fast,
}

impl QualityMode {
    pub const ALL: [&'static str; 2] = ["max", "fast"];

    pub fn as_str(self) -> &'static str {
        match self {
            QualityMode::Max => "max",
            QualityMode::Fast => "fast",
        }
    }

    pub fn is_max(self) -> bool {
        matches!(self, QualityMode::Max)
    }

    pub fn is_fast(self) -> bool {
        matches!(self, QualityMode::Fast)
    }

    /// Lenient parse, mirroring Python's `quality_mode_of`: an unrecognised
    /// (or empty) value falls back to [`QualityMode::Max`]. The config only
    /// ever applies a default, so a user's explicit choice is never
    /// rewritten.
    pub fn parse_lenient(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "fast" => QualityMode::Fast,
            _ => QualityMode::Max,
        }
    }

    pub fn parse_opt(value: Option<&str>) -> Self {
        match value {
            Some(v) => Self::parse_lenient(v),
            None => Self::default(),
        }
    }
}

impl fmt::Display for QualityMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QualityMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "max" => Ok(QualityMode::Max),
            "fast" => Ok(QualityMode::Fast),
            other => Err(other.to_string()),
        }
    }
}

/// Which route a page takes through the pipeline.
///
/// - [`PageRoute::Text`] — the PDF text layer is healthy enough.
/// - [`PageRoute::Hybrid`] — degraded text layer *and* a page image, only
///   reachable in `max` quality mode.
/// - [`PageRoute::Image`] — scanned page, vision only.
/// - [`PageRoute::Empty`] — nothing usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageRoute {
    Text,
    Image,
    Hybrid,
    Empty,
}

impl PageRoute {
    pub fn as_str(self) -> &'static str {
        match self {
            PageRoute::Text => "text",
            PageRoute::Image => "image",
            PageRoute::Hybrid => "hybrid",
            PageRoute::Empty => "empty",
        }
    }

    /// Port of Python's `page_route(health, has_image, quality_mode)`.
    /// `verdict` is the `health["verdict"]` value (`healthy` / `degraded` /
    /// `scanned` / anything else).
    pub fn from_verdict(verdict: &str, has_image: bool, quality: QualityMode) -> Self {
        match verdict {
            "healthy" => PageRoute::Text,
            "degraded" => {
                if has_image && quality.is_max() {
                    PageRoute::Hybrid
                } else {
                    PageRoute::Text
                }
            }
            "scanned" if has_image => PageRoute::Image,
            _ => PageRoute::Empty,
        }
    }

    /// True when the route needs a rendered page image from the document.
    pub fn needs_image(self) -> bool {
        matches!(self, PageRoute::Image | PageRoute::Hybrid)
    }

    /// True when the route uses extracted text at all.
    pub fn uses_text(self) -> bool {
        matches!(self, PageRoute::Text | PageRoute::Hybrid)
    }
}

impl fmt::Display for PageRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PageRoute {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "text" => Ok(PageRoute::Text),
            "image" => Ok(PageRoute::Image),
            "hybrid" => Ok(PageRoute::Hybrid),
            "empty" => Ok(PageRoute::Empty),
            other => Err(other.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_mode_defaults_to_max() {
        assert_eq!(QualityMode::default(), QualityMode::Max);
        assert_eq!(QualityMode::parse_lenient(""), QualityMode::Max);
        assert_eq!(QualityMode::parse_lenient("MAX"), QualityMode::Max);
        assert_eq!(QualityMode::parse_lenient("fast"), QualityMode::Fast);
        assert_eq!(QualityMode::parse_lenient("nonsense"), QualityMode::Max);
        assert_eq!(QualityMode::parse_opt(None), QualityMode::Max);
    }

    #[test]
    fn page_route_matrix() {
        assert_eq!(
            PageRoute::from_verdict("healthy", false, QualityMode::Max),
            PageRoute::Text
        );
        assert_eq!(
            PageRoute::from_verdict("healthy", true, QualityMode::Max),
            PageRoute::Text
        );
        // degraded + image is hybrid only in max mode
        assert_eq!(
            PageRoute::from_verdict("degraded", true, QualityMode::Max),
            PageRoute::Hybrid
        );
        assert_eq!(
            PageRoute::from_verdict("degraded", true, QualityMode::Fast),
            PageRoute::Text
        );
        assert_eq!(
            PageRoute::from_verdict("degraded", false, QualityMode::Max),
            PageRoute::Text
        );
        assert_eq!(
            PageRoute::from_verdict("scanned", true, QualityMode::Max),
            PageRoute::Image
        );
        assert_eq!(
            PageRoute::from_verdict("scanned", false, QualityMode::Max),
            PageRoute::Empty
        );
        assert_eq!(
            PageRoute::from_verdict("garbage", true, QualityMode::Max),
            PageRoute::Empty
        );
    }

    #[test]
    fn route_helpers() {
        assert!(PageRoute::Image.needs_image());
        assert!(PageRoute::Hybrid.needs_image());
        assert!(!PageRoute::Text.needs_image());
        assert!(PageRoute::Text.uses_text());
        assert!(PageRoute::Hybrid.uses_text());
        assert!(!PageRoute::Image.uses_text());
    }

    #[test]
    fn round_trips() {
        for q in [QualityMode::Max, QualityMode::Fast] {
            assert_eq!(q.as_str().parse::<QualityMode>().unwrap(), q);
        }
        for p in [
            PageRoute::Text,
            PageRoute::Image,
            PageRoute::Hybrid,
            PageRoute::Empty,
        ] {
            assert_eq!(p.as_str().parse::<PageRoute>().unwrap(), p);
        }
    }
}
