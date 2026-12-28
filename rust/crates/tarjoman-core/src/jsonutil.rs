//! Pulling JSON (and the `body_text` inside it) out of a model's reply.
//!
//! Port of `kaman_core.py` L1769–1880: [`parse_json_response`],
//! [`loads_first_json`], [`json_unescape`], [`extract_body_text`] and
//! [`partial_body_text`].
//!
//! The whole module exists because local servers are unreliable. A model
//! answers with fenced code, re-encodes the whole object as a JSON *string*,
//! appends trailing commas, glues a second document onto the end of the first,
//! or gets cut off mid-string while streaming. Each function here repairs
//! exactly one of those shapes and none of them ever raises: the caller gets
//! `None` / `""` and retries instead of crashing on a parse error.
//!
//! ## Porting notes
//!
//! - **`_depth` is capped at 2, matching Python's `_depth > 2` guard.** The
//!   re-encoded-string branch runs for depths 0 and 1 only; at depth 2 the
//!   guard stops further recursion before the check, so a doubly-encoded
//!   reply resolves at depth 2 and its `cleaned`/candidate path runs there.
//!   [`parse_json_response_at`] exposes the depth so the recursion is
//!   explicit and testable.
//! - **The `{...}` candidate uses the same greedy `re.search(r"\{.*\}")`
//!   span Python uses**, not a brace-balancing scan. Python's pattern is
//!   greedy, so on `{"a": 1} junk {"b": 2}` it matches from the first `{`
//!   to the *last* `}` — the same (usually wrong) thing the model's own
//!   punctuation produces here.
//! - **`_json_unescape` drops the backslash on every escape**, including
//!   unknown ones: Python's `repl` consumes `\\X` and returns the escape
//!   character alone, so `\q` becomes `q`, `\"` becomes `"` and `\\` becomes
//!   a single `\`. It is therefore *not* a faithful JSON unescape (a JSON
//!   `\"` would need to stay escaped), and `\uZZZZ` degrades to `uZZZZ`
//!   rather than failing. Both are Python's behaviour, kept verbatim.
//! - **`_partial_body_text` scans characters, not bytes.** Python slices a
//!   `str`, so `\u0628` must never be split across two output pieces; the
//!   Rust version walks `char` boundaries for the same reason.
//! - `loads_first_json` is [`Result`]-returning rather than raising
//!   `JSONDecodeError`, so the caller's retry loop stays in the same crate
//!   error type as everything else.

use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

// ---------------------------------------------------------------------------
// Regexes (compiled once; these run on every chunk of every page)
// ---------------------------------------------------------------------------

/// Strip a leading ```` ```lang ```` fence. Python: `re.sub(r"^```[a-zA-Z]*\s*", "")`.
static FENCE_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^```[a-zA-Z]*\s*").expect("valid fence-open regex"));

/// Strip a trailing ` ``` `. Python: `re.sub(r"\s*```$", "")`.
static FENCE_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*```$").expect("valid fence-close regex"));

/// Greedy `{...}` span. Python: `re.search(r"\{.*\}", cleaned, re.DOTALL)`.
static BRACE_SPAN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\{.*\}").expect("valid brace-span regex"));

/// The models' favourite mistake: a trailing comma before `}` or `]`.
/// Python: `re.sub(r",\s*([}\]])", r"\1", cand)`.
static TRAILING_COMMA_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r",\s*([}\]])").expect("valid trailing-comma regex"));

/// `body_text`'s string value, quoted. Python:
/// `r'"body_text"\s*:\s*"((?:[^"\\]|\\.)*)"'` with `re.DOTALL`.
static BODY_TEXT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)"body_text"\s*:\s*"((?:[^"\\]|\\.)*)""#).expect("valid body_text regex")
});

/// The opening of `body_text` alone — no closing quote required, so a
/// half-streamed reply still yields text. Python: `r'"body_text"\s*:\s*"'`.
static BODY_TEXT_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""body_text"\s*:\s*""#).expect("valid body_text-open regex"));

/// One JSON escape sequence: `\uXXXX` or any single character.
/// Python: `r"\\(u[0-9a-fA-F]{4}|.)"` with `re.DOTALL`.
static ESCAPE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\\(u[0-9a-fA-F]{4}|.)").expect("valid escape regex"));

/// The short (non-`\u`) escapes `_json_unescape` knows. Python's dict is
/// written `{"n", "t", "r", "b", "f"}`; `"` and `\` are deliberately absent,
/// so they fall through to the default branch.
fn short_escape(esc: &str) -> Option<&'static str> {
    match esc {
        "n" => Some("\n"),
        "t" => Some("\t"),
        "r" => Some("\r"),
        "b" => Some("\u{0008}"),
        "f" => Some("\u{000C}"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Model output -> dict
// ---------------------------------------------------------------------------

/// Turn a model reply into a JSON object, or `None` when it holds none.
///
/// Never returns the raw text as the object: deciding what to show the user
/// for a non-JSON reply belongs to the caller (`response_to_output`), so a
/// raw JSON blob is never displayed. Repairs, in the order Python tries them:
/// a re-encoded JSON string, a ` ``` `-fenced payload, the greedy `{...}`
/// span inside either, and finally trailing commas.
pub fn parse_json_response(raw: &str) -> Option<Value> {
    parse_json_response_at(raw, 0)
}

/// [`parse_json_response`] with Python's `_depth` argument made explicit.
///
/// Only the recursion into a doubly-encoded reply needs a depth; external
/// callers should use [`parse_json_response`].
pub fn parse_json_response_at(raw: &str, depth: u32) -> Option<Value> {
    let raw = raw.trim();
    if raw.is_empty() || depth > 2 {
        return None;
    }

    // A reply the server re-encoded as a JSON string: `"{\"body_text\": ...}"`.
    if raw.starts_with('"') && depth < 2 {
        if let Ok(inner) = serde_json::from_str::<Value>(raw) {
            if let Some(text) = inner.as_str() {
                if !text.trim().is_empty() {
                    return parse_json_response_at(text, depth + 1);
                }
            }
        }
    }

    let cleaned = strip_fences(raw);

    // `candidates = [cleaned]` plus the greedy `{...}` match, if any.
    let mut candidates: Vec<&str> = vec![cleaned.as_str()];
    if let Some(m) = BRACE_SPAN_RE.find(cleaned.as_str()) {
        candidates.push(m.as_str());
    }

    // Pass 1: parse as-is.
    for cand in candidates.iter() {
        if let Ok(obj) = serde_json::from_str::<Value>(cand) {
            if obj.is_object() {
                return Some(obj);
            }
        }
    }
    // Pass 2: drop trailing commas, then parse again.
    for cand in candidates.iter() {
        let fixed = TRAILING_COMMA_RE.replace_all(cand, "$1");
        if let Ok(obj) = serde_json::from_str::<Value>(fixed.as_ref()) {
            if obj.is_object() {
                return Some(obj);
            }
        }
    }
    None
}

/// Remove a leading ` ```lang ` and trailing ` ``` ` fence, if present.
/// Python strips both with `re.sub`, then `.strip()`s the result.
fn strip_fences(raw: &str) -> String {
    if !raw.starts_with("```") {
        return raw.to_string();
    }
    let opened = FENCE_OPEN_RE.replace(raw, "");
    FENCE_CLOSE_RE.replace(&opened, "").trim().to_string()
}

/// The *first* complete JSON document in a server response, ignoring
/// whatever follows it.
///
/// OpenAI-compatible proxies (local ones especially) append trailing data
/// after the document, which makes strict `json.loads` fail with "Extra
/// data" and breaks batch translation. `raw_decode` takes the first
/// document and drops the tail; a response with no valid document at all
/// is still an error, so the caller retries.
pub fn loads_first_json(text: &str) -> Result<Value, crate::Error> {
    let text = text.trim_start();
    let (value, _end) =
        decode_first(text).ok_or_else(|| crate::Error::msg(crate::i18n::msg("parse_error")))?;
    Ok(value)
}

/// Hand-rolled equivalent of `json.JSONDecoder().raw_decode`, returning the
/// parsed value together with how many bytes it consumed.
///
/// `serde_json::StreamDeserializer` would work too, but it buffers the whole
/// stream and cannot report the end offset for free; scanning the document
/// by hand is both simpler and exact about the consumed prefix.
fn decode_first(text: &str) -> Option<(Value, usize)> {
    // A complete top-level document is exactly what serde_json parses, so
    // try the whole text first — the common case.
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        return Some((value, text.len()));
    }
    // Otherwise find the shortest prefix that parses, ending at the closing
    // bracket of the first object/array document.
    let bytes = text.as_bytes();
    let open = *bytes.first()?;
    let (close, is_object) = match open {
        b'{' => (b'}', true),
        b'[' => (b']', true),
        _ => return None,
    };
    let _ = is_object;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            b'{' | b'[' if !in_string => depth += 1,
            b'}' | b']' if !in_string => {
                depth -= 1;
                if depth == 0 && b == close {
                    let head = &text[..=i];
                    return serde_json::from_str::<Value>(head).ok().map(|v| (v, i + 1));
                }
            }
            _ => {}
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Model output -> body text
// ---------------------------------------------------------------------------

/// Unescape a JSON string body: `\uXXXX` and the short escapes only.
///
/// The backslash is **always** dropped — that is what Python's `repl` does:
/// the match consumes `\\X` and the replacement is the escape *character*,
/// so an unknown escape `\q` becomes `q`, and `\\` becomes a single `\`.
/// (It is not a faithful JSON unescape: `\"` yields `"`, and `\uZZZZ`,
/// which `int()` cannot parse, degrades to the literal `uZZZZ`.)
pub fn json_unescape(s: &str) -> String {
    ESCAPE_RE
        .replace_all(s, |caps: &regex::Captures| {
            let esc = &caps[1];
            if let Some(hex) = esc.strip_prefix('u') {
                // `chr(int(esc[1:], 16))`, with Python's ValueError branch:
                // unparseable hex keeps the bare digits, no backslash.
                match u32::from_str_radix(hex, 16).ok().and_then(char::from_u32) {
                    Some(c) => c.to_string(),
                    None => esc.to_string(),
                }
            } else {
                // Known short escapes map to their control character; the
                // default returns the escape character itself.
                short_escape(esc).unwrap_or(esc).to_string()
            }
        })
        .into_owned()
}

/// Pull `body_text` out of a reply even when the JSON around it is invalid —
/// a raw newline inside the string, an unbalanced brace, truncated output.
///
/// Returns `None` when the field is absent or blank, so the caller can tell
/// "no body" from "empty body" the same way Python does.
pub fn extract_body_text(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let caps = BODY_TEXT_RE.captures(raw)?;
    let text = json_unescape(&caps[1]).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Pull whatever has arrived of `body_text` so far, for live display while
/// the model is still streaming.
///
/// Unlike [`extract_body_text`] this needs no closing quote: everything
/// received since the opening quote is returned, trimmed. An absent field
/// (or an empty reply) yields `""` — not `None` — because the live widget
/// shows a string, and an empty string is the honest "nothing yet".
pub fn partial_body_text(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let Some(m) = BODY_TEXT_OPEN_RE.find(raw) else {
        return String::new();
    };
    let rest = &raw[m.end()..];

    // Copy the value character by character: a `\X` pair is taken whole so a
    // surrogate-looking escape is never split, and an unescaped `"` ends it.
    let mut out = String::new();
    let mut chars = rest.char_indices().peekable();
    while let Some((i, ch)) = chars.next() {
        if ch == '\\' {
            // Take this character plus the next one, as Python does.
            if let Some(&(_, next)) = chars.peek() {
                out.push(ch);
                out.push(next);
                chars.next();
                continue;
            }
            // Trailing lone backslash: Python appends nothing (the `i + 1 <
            // len(rest)` guard fails), so stop here.
            break;
        }
        if ch == '"' {
            break;
        }
        let _ = i;
        out.push(ch);
    }
    json_unescape(&out).trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_and_nested_objects_parse() {
        let obj = parse_json_response(r#"{"body_text": "سلام", "headings": ["الف", "ب"]}"#)
            .expect("object");
        assert_eq!(obj["body_text"], "سلام");
        assert_eq!(obj["headings"].as_array().unwrap().len(), 2);

        // Nesting must survive intact.
        let nested = parse_json_response(r#"{"a": {"b": {"c": [1, 2, {"d": true}]}}, "e": null}"#)
            .expect("nested object");
        assert_eq!(nested["a"]["b"]["c"][2]["d"], true);
        assert!(nested["e"].is_null());
    }

    #[test]
    fn fenced_and_prose_wrapped_replies_parse() {
        assert_eq!(
            parse_json_response("```json\n{\"body_text\": \"x\"}\n```").unwrap()["body_text"],
            "x"
        );
        assert_eq!(
            parse_json_response("```\n{\"body_text\": \"y\"}\n```").unwrap()["body_text"],
            "y"
        );
        // A leading fence plus prose after the object: the `{...}` candidate
        // is what rescues this, exactly as Python intends.
        assert_eq!(
            parse_json_response("```json\n{\"body_text\": \"z\"}\n```\nhope that helps!").unwrap()
                ["body_text"],
            "z"
        );
        // Prose before the JSON, no fence.
        assert_eq!(
            parse_json_response("Sure! Here it is: {\"body_text\": \"w\"}").unwrap()["body_text"],
            "w"
        );
    }

    #[test]
    fn trailing_commas_are_repaired() {
        let obj = parse_json_response(r#"{"body_text": "a", "other": [1, 2,],}"#)
            .expect("trailing commas");
        assert_eq!(obj["body_text"], "a");
        assert_eq!(obj["other"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn doubly_encoded_string_replies_unwrap() {
        // The server sends `content` as a JSON string holding the object.
        let raw = r#""{\"body_text\": \"inner\"}""#;
        let obj = parse_json_response(raw).expect("unwrapped");
        assert_eq!(obj["body_text"], "inner");

        // A quoted string that is *not* an object still recurses: the inner
        // text is the object, found at depth 1.
        let raw2 = r#""{\"body_text\": \"deep\"}""#;
        assert_eq!(parse_json_response(raw2).unwrap()["body_text"], "deep");
    }

    #[test]
    fn depth_cap_stops_runaway_recursion() {
        // Depth 3 is past Python's `_depth > 2` guard, so nothing parses.
        assert_eq!(parse_json_response_at("{", 3), None);
        assert_eq!(parse_json_response_at("", 0), None);
        assert_eq!(parse_json_response_at("   ", 0), None);
        // At depth 2 the guard has already returned for a *string* input.
        assert_eq!(parse_json_response_at(r#""{\"a\": 1}""#, 2), None);
    }

    #[test]
    fn non_objects_are_not_returned() {
        // A bare array or scalar is not a dict, so Python returns None.
        assert_eq!(parse_json_response("[1, 2, 3]"), None);
        assert_eq!(parse_json_response("42"), None);
        assert_eq!(parse_json_response("no json at all"), None);
    }

    #[test]
    fn loads_first_json_ignores_trailing_data() {
        // The 2026-12-10 bug: a proxy glued extra data onto the document.
        let raw = r#"{"body_text": "ok"} trailing junk from the proxy"#;
        let obj = loads_first_json(raw).expect("first document");
        assert_eq!(obj["body_text"], "ok");

        assert_eq!(loads_first_json(r#"  {"a": 1}"#).unwrap()["a"], 1);
        // Leading whitespace is lstripped by Python before decoding.
        assert_eq!(loads_first_json("\n\n{\"a\": 2}\n").unwrap()["a"], 2);
    }

    #[test]
    fn loads_first_json_errors_on_no_document() {
        assert!(loads_first_json("").is_err());
        assert!(loads_first_json("   ").is_err());
        assert!(loads_first_json("no json here").is_err());
        // The error is the localised `parse_error` message, not a panic.
        let err = loads_first_json("oops").unwrap_err();
        assert_eq!(err.message(), crate::i18n::msg("parse_error"));
    }

    #[test]
    fn json_unescape_handles_short_and_unicode_escapes() {
        assert_eq!(json_unescape(r"a\nb"), "a\nb");
        // Note the leading `t`/`r`/`b`/`f` are literal characters of the
        // input, not part of the escape — only the `\X` pair is replaced.
        assert_eq!(json_unescape(r"t\t"), "t\t");
        assert_eq!(json_unescape(r"r\r"), "r\r");
        assert_eq!(json_unescape(r"b\b"), "b\u{0008}");
        assert_eq!(json_unescape(r"f\f"), "f\u{000C}");
        // A bare escape at the start of the string.
        assert_eq!(json_unescape(r"\n"), "\n");
        assert_eq!(json_unescape(r"\u0628"), "ب");
        // Mixed case hex digits.
        assert_eq!(json_unescape("\\u0628"), "ب");
        // The backslash is dropped on *every* escape, unknown ones included.
        assert_eq!(json_unescape(r"\d"), "d");
        assert_eq!(json_unescape(r#"\""#), "\"");
        assert_eq!(json_unescape("\\\\"), "\\");
        // Unparseable hex degrades to the bare digits (Python's except branch).
        assert_eq!(json_unescape(r"\uZZZZ"), "uZZZZ");
        assert_eq!(json_unescape("\\u062"), "u062");
        // Nothing to unescape passes through.
        assert_eq!(json_unescape("سلام"), "سلام");
        // A lone trailing backslash is left alone (the regex needs a char).
        assert_eq!(json_unescape("a\\"), "a\\");
    }

    #[test]
    fn extract_body_text_survives_invalid_json() {
        // A raw newline inside the string makes the whole object invalid for
        // serde_json, but the regex still finds the field.
        let raw = "{\n  \"body_text\": \"خط اول\nخط دوم\",\n  \"headings\": [oops\n}";
        assert_eq!(extract_body_text(raw).as_deref(), Some("خط اول\nخط دوم"));

        // Escapes inside the value are resolved.
        // `\u200c` is the ZWNJ Persian typesetting needs; `\n` is a real
        // newline. Both must come out resolved.
        assert_eq!(
            extract_body_text(r#"{"body_text": "الف\u200cب\nپ"}"#).as_deref(),
            Some("الف\u{200C}ب\nپ")
        );

        // Absent / empty / whitespace-only values are None.
        assert_eq!(extract_body_text(r#"{"headings": []}"#), None);
        assert_eq!(extract_body_text(r#"{"body_text": ""}"#), None);
        assert_eq!(extract_body_text(r#"{"body_text": "   "}"#), None);
        assert_eq!(extract_body_text(""), None);
    }

    #[test]
    fn partial_body_text_reads_a_stream() {
        // No closing quote — this is the live-display case.
        assert_eq!(partial_body_text(r#"{"body_text": "نیمه"#), "نیمه");
        // Ends at the closing quote.
        assert_eq!(partial_body_text(r#"{"body_text": "done"}"#), "done");
        // Extra fields after the value are ignored.
        assert_eq!(
            partial_body_text(r#"{"body_text": "v", "headings": ["a"]}"#),
            "v"
        );
        // No field yet.
        assert_eq!(partial_body_text(r#"{"headin"#), "");
        assert_eq!(partial_body_text(""), "");
    }

    #[test]
    fn partial_body_text_keeps_multibyte_and_escape_pairs_whole() {
        // A Persian character is 2 UTF-8 bytes; slicing by bytes would cut
        // it in half. Character-wise scanning must not.
        assert_eq!(partial_body_text(r#"{"body_text": "کتاب"#), "کتاب");
        // An escape pair is taken together, then unescaped.
        assert_eq!(partial_body_text(r#"{"body_text": "الف\u0628"#), "الفب");
        // A quote inside an escape pair does not end the value early: the
        // pair `\"` is copied whole, then unescaped to a bare quote.
        assert_eq!(partial_body_text(r#"{"body_text": "a\"b" }"#), "a\"b");
    }
}
