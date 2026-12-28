//! Scratch probes for the `regex`-vs-Python differences that shaped the port.
//!
//! These are not a second test suite: every behavioural conclusion they reached
//! already has an assertion in the module that owns it. What is kept are the
//! two *engine* facts that no single module can assert on its own, because they
//! are properties of the `regex` crate rather than of any one pattern.
//!
//! 1. **`regex`'s `\w` is not Python's `\w`.** Python matches
//!    `str.isalnum() or c == '_'`; U+200C (ZWNJ) is category `Cf`, so Python
//!    excludes it while `regex` includes it. A greedy `\w{2,}` therefore
//!    swallows an existing half-space and re-inserts one — which is why
//!    [`crate::cleanup`]'s word class is a positive
//!    `[\p{Alphabetic}\p{M}\p{N}\p{Pc}]` set rather than `\w`.
//! 2. **`regex::Regex::split` does not interleave capture groups.** Python's
//!    `re.split(r"(,)", "a,b")` returns `['a', ',', 'b']`; `regex`'s returns
//!    only the pieces. `cleanup`'s title-digit pass needs the separators
//!    preserved, so it walks the matches by hand.
//!
//! Dropped from here, with the reason: the endnote/nav regex equivalence trace,
//! the `clean_output_markdown` → `polish_persian` → `isolate_latin_runs`
//! pipeline trace and the title-split trace were pure printing, and their
//! conclusions now live in `page::clean_page_text` and
//! `cleanup::clean_output_markdown`. The `_review_pass` gate tracing became
//! `qc::tests::review_rejects_a_renumbered_marker`.

#[cfg(test)]
mod tests {
    use regex::Regex;

    /// `regex`'s `\w` matches the ZWNJ; Python's does not.
    ///
    /// The second half is the failure the difference causes: a greedy
    /// `(\w{2,})suffix` swallows a half-space that is already there, so the
    /// replacement puts a *second* one in. `cleanup::WORD` is the class that
    /// behaves like Python's.
    #[test]
    fn regex_w_is_not_python_w() {
        let zwnj = '\u{200C}';
        let z = zwnj.to_string();

        assert!(Regex::new(r"\w").unwrap().is_match(&z));
        assert!(!crate::cleanup::is_word_char(zwnj));
        // The isolates are `Cf` too, and Python excludes them as well.
        assert!(!crate::cleanup::is_word_char('\u{2068}'));
        assert!(!crate::cleanup::is_word_char('\u{2069}'));

        let crossed: Vec<String> = Regex::new(r"(\w{2,})(ها)")
            .unwrap()
            .captures_iter(&format!("ماه{z}ها"))
            .map(|c| c[0].to_string())
            .collect();
        assert_eq!(crossed.len(), 1, "{crossed:?}");
        assert!(
            crossed[0].contains(&z),
            "greedy \\w crossed the ZWNJ: {crossed:?}"
        );

        let clean: Vec<String> = Regex::new(&format!(r"({}{{2,}})(ها)", crate::cleanup::WORD))
            .unwrap()
            .captures_iter(&format!("ماه{z}ها"))
            .map(|c| c[0].to_string())
            .collect();
        assert!(
            clean.iter().all(|m| !m.contains(&z)),
            "the Python-like class must not swallow the ZWNJ: {clean:?}"
        );
    }

    /// `regex`'s `split` drops the captured separators that Python interleaves.
    #[test]
    fn split_drops_capture_groups() {
        let re = Regex::new(r"(,)").unwrap();
        let pieces: Vec<&str> = re.split("a,b").collect();
        assert_eq!(
            pieces,
            ["a", "b"],
            "regex::split must not keep the separator"
        );

        // `cleanup::split_capturing` exists because of this: it pushes each
        // match between the pieces, which is what lets the title pass leave the
        // separators — and the guillemets around a Latin title — alone.
        let title = "کتاب «Aus meinem Leben» و سرود «Jesu meine Zuversicht» است.";
        let re_title = Regex::new(r"«[^»\n]*[A-Za-z][^»\n]*»").unwrap();
        let mut last = 0usize;
        let mut parts: Vec<String> = Vec::new();
        for caps in re_title.captures_iter(title) {
            let m = caps.get_match();
            parts.push(title[last..m.start()].to_string());
            parts.push(m.as_str().to_string());
            last = m.end();
        }
        parts.push(title[last..].to_string());
        assert_eq!(
            parts,
            [
                "کتاب ",
                "«Aus meinem Leben»",
                " و سرود ",
                "«Jesu meine Zuversicht»",
                " است.",
            ]
        );
    }
}
