//! Automatic chunking and rolling context.
//!
//! Ports `_pack_units` / `_split_long_unit` / `split_into_chunks` /
//! `rolling_context` from `kaman_core.py`.
//!
//! All limits are **character** counts, not bytes — Persian and Arabic text
//! must be measured with `.chars().count()`, never `len()`.

use std::sync::LazyLock;

use regex::Regex;

/// Blank-line paragraph separator (`\n\s*\n` in the Python source).
static PARAGRAPH_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n\s*\n").unwrap());

/// Sentence terminators recognised by `split_long_unit`'s lookbehind split:
/// `. ! ? ؟ … :`
const SENTENCE_ENDERS: [char; 6] = ['.', '!', '?', '؟', '…', ':'];

/// Equivalent of Python's `re.split(r"(?<=[.!?؟…:])\s+", unit)`.
///
/// The `regex` crate has no look-around, so this is hand-rolled: a boundary
/// exists where a sentence ender is immediately followed by a run of
/// whitespace, and the whitespace run is consumed (dropped), exactly as
/// `re.split` does.
fn split_sentences(unit: &str) -> Vec<String> {
    let cs: Vec<char> = unit.chars().collect();
    let mut out: Vec<String> = vec![String::new()];
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        out.last_mut().expect("non-empty").push(c);
        if SENTENCE_ENDERS.contains(&c) {
            let mut j = i + 1;
            if j < cs.len() && cs[j].is_whitespace() {
                while j < cs.len() && cs[j].is_whitespace() {
                    j += 1;
                }
                out.push(String::new());
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out.retain(|s| !s.is_empty());
    out
}

/// Greedy word packing for a single sentence longer than `max_chars`.
fn split_words(unit: &str, max_chars: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut wbuf = String::new();
    for word in unit.split_whitespace() {
        let wlen = word.chars().count();
        if !wbuf.is_empty() && wbuf.chars().count() + 1 + wlen > max_chars {
            out.push(std::mem::take(&mut wbuf));
        }
        if wbuf.is_empty() {
            wbuf.push_str(word);
        } else {
            wbuf.push(' ');
            wbuf.push_str(word);
        }
    }
    if !wbuf.is_empty() {
        out.push(wbuf);
    }
    out
}

/// Pack units into chunks of at most `max_chars` characters, joining with
/// `sep`. Empty/whitespace-only units are skipped.
pub fn pack_units(units: &[String], max_chars: usize, sep: &str) -> Vec<String> {
    let sep_len = sep.chars().count();
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    for unit in units {
        let unit = unit.trim();
        if unit.is_empty() {
            continue;
        }
        let ulen = unit.chars().count();
        if !current.is_empty() && current.chars().count() + sep_len + ulen > max_chars {
            chunks.push(std::mem::take(&mut current));
            current = unit.to_string();
        } else if current.is_empty() {
            current = unit.to_string();
        } else {
            current.push_str(sep);
            current.push_str(unit);
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Convenience wrapper using the "\n\n" separator the caller always passes.
pub fn pack_paragraphs(units: &[String], max_chars: usize) -> Vec<String> {
    pack_units(units, max_chars, "\n\n")
}

/// Break one over-long paragraph into sentence (then word) sized pieces.
pub fn split_long_unit(unit: &str, max_chars: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut buf = String::new();
    for sent in split_sentences(unit) {
        let slen = sent.chars().count();
        if slen > max_chars {
            if !buf.is_empty() {
                out.push(std::mem::take(&mut buf));
            }
            out.extend(split_words(&sent, max_chars));
        } else if !buf.is_empty() && buf.chars().count() + 1 + slen > max_chars {
            out.push(std::mem::take(&mut buf));
            buf = sent;
        } else if buf.is_empty() {
            buf = sent;
        } else {
            buf.push(' ');
            buf.push_str(&sent);
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

/// Split a page/section text into chunks of at most `max_chars` characters,
/// preferring paragraph boundaries, then sentence boundaries, then words.
pub fn split_into_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    if text.chars().count() <= max_chars {
        return vec![text.to_string()];
    }
    let mut units: Vec<String> = Vec::new();
    for para in PARAGRAPH_RE.split(text) {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        if para.chars().count() > max_chars {
            units.extend(split_long_unit(para, max_chars));
        } else {
            units.push(para.to_string());
        }
    }
    pack_paragraphs(&units, max_chars)
}

/// The rolling context tail handed to the next chunk: the last `tail_len`
/// characters of the previous translation, trimmed back to a word boundary
/// when that boundary is close enough to be cheap (within 80 chars).
///
/// `tail_len <= 0` disables the context.
pub fn rolling_context(translation: &str, tail_len: usize) -> String {
    if tail_len == 0 {
        return String::new();
    }
    let chars: Vec<char> = translation.chars().collect();
    if chars.len() <= tail_len {
        return translation.to_string();
    }
    let tail: String = chars[chars.len() - tail_len..].iter().collect();
    if let Some(cut) = tail.find(' ') {
        if cut > 0 && cut < 80 {
            return tail[cut..].to_string();
        }
    }
    tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_under_the_limit_pass_through() {
        assert_eq!(
            split_into_chunks("  hello  ", 100),
            vec!["hello".to_string()]
        );
        assert!(split_into_chunks("   ", 100).is_empty());
        assert!(split_into_chunks("", 100).is_empty());
    }

    #[test]
    fn paragraphs_are_preserved_and_packed() {
        let a = "ا".repeat(50);
        let b = "ب".repeat(50);
        let text = format!("{a}\n\n{b}\n\n{}", "پ".repeat(50));
        let chunks = split_into_chunks(&text, 120);
        assert!(chunks.len() >= 2, "{chunks:?}");
        for c in &chunks {
            assert!(c.chars().count() <= 120, "{}", c.chars().count());
        }
        // Nothing is lost.
        let joined: String = chunks.join("\n\n");
        assert_eq!(joined.chars().count(), text.chars().count());
    }

    #[test]
    fn sentence_boundaries_prefer_paragraph_ends() {
        let text = "First sentence here. Second sentence here. Third one too.";
        let chunks = split_into_chunks(text, 40);
        assert!(chunks.len() > 1);
        for c in &chunks {
            assert!(c.chars().count() <= 40);
        }
        // A chunk must not end mid-word when a space was available.
        assert!(chunks.iter().all(|c| !c.ends_with(' ')));
    }

    #[test]
    /// Python's `_split_long_unit` only breaks on sentence and whitespace
    /// boundaries: a single over-long *word* is passed through whole, and the
    /// caller's limit is advisory for that case.
    fn long_unbroken_word_is_passed_through() {
        let word = "x".repeat(300);
        let chunks = split_long_unit(&word, 100);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].chars().count(), 300);
    }

    #[test]
    fn arabic_and_persian_are_counted_in_chars_not_bytes() {
        // 200 Persian chars = 400 UTF-8 bytes; the limit must be respected
        // on the character count, otherwise chunks overflow the model.
        // Spaced words, so the word packer actually has boundaries to use.
        let text = vec!["سلام"; 50].join(" ");
        assert_eq!(text.chars().count(), 249);
        let chunks = split_into_chunks(&text, 60);
        assert!(chunks.iter().all(|c| c.chars().count() <= 60), "{chunks:?}");
        assert!(chunks.len() >= 4, "{chunks:?}");
        // Nothing is lost.
        assert_eq!(chunks.join(" ").chars().count(), text.chars().count());
    }

    #[test]
    fn rolling_context_trims_to_word_boundary() {
        // The space sits at index 69 of the tail (< 80), so the context is
        // trimmed back to it: a partial word is cheaper to drop than to
        // carry into the next prompt.
        let text = format!("{} {}", "a".repeat(100), "b".repeat(30));
        let ctx = rolling_context(&text, 100);
        assert!(ctx.chars().count() <= 100);
        assert!(ctx.starts_with(' '), "expected a word boundary: {ctx:?}");
        assert!(text.ends_with(&ctx));
        assert_eq!(ctx.chars().count(), 31);
    }

    #[test]
    fn rolling_context_keeps_the_tail_when_no_boundary_is_close() {
        // The only space sits at index 91 of the tail (> 80), so the raw
        // tail is kept verbatim — matching Python's `0 < cut < 80` guard.
        let text = format!("{} tail-end", "a".repeat(200));
        let ctx = rolling_context(&text, 100);
        assert_eq!(ctx.chars().count(), 100);
        assert!(ctx.starts_with('a'));
    }

    #[test]
    fn rolling_context_short_text_is_returned_whole() {
        assert_eq!(rolling_context("کوتاه", 100), "کوتاه");
        assert_eq!(rolling_context("anything", 0), "");
        // A tail with no space inside the first 80 chars is kept as-is.
        let text = format!("{} {}", "x".repeat(200), "y".repeat(200));
        let ctx = rolling_context(&text, 100);
        assert_eq!(ctx.chars().count(), 100);
    }

    #[test]
    fn sentence_split_matches_python_lookbehind() {
        assert_eq!(split_sentences("a. b! c? d"), vec!["a.", "b!", "c?", "d"]);
        assert_eq!(split_sentences("پ. د"), vec!["پ.", "د"]);
        assert_eq!(split_sentences("no enders here"), vec!["no enders here"]);
        // Trailing whitespace run is dropped, not kept.
        assert_eq!(split_sentences("a.  "), vec!["a."]);
    }
}
