//! A forgiving search for the `edit_file` tool's `oldText`.
//!
//! The agent writes `oldText` from memory of a file it read some turns ago, and small
//! things go wrong: a hyphen where the file has an em dash, curly quotes, a non-breaking
//! space, spaces at the end of a line, a line one space off in its indentation. The exact
//! search then answers "not found" and the agent can only guess again. `locate` is tried
//! after the exact search (and its CRLF variant) fails:
//!
//! 1. the same search with dashes, quotes and unusual spaces folded to plain ones and the
//!    spaces at line ends and the `\r` of CRLF ignored (the file's own indentation is kept);
//! 2. a search by whole lines with the indentation ignored. It is applied only when every
//!    non-blank line of `oldText` is off by the same indentation, and `newText` is then
//!    shifted by that amount, so the edit does not change the file's indentation (Python!);
//! 3. otherwise it finds the closest lines of the file, so the error can show them.
//!
//! A match is used only when it is the single one; two or more are reported as ambiguous.

pub enum Located {
    /// Replace `content[start..end]` with `new_text` (already fitted to the file's line endings and indentation).
    One {
        start: usize,
        end: usize,
        new_text: String,
        note: String,
    },
    /// The text matches this many places after folding: more context is needed.
    Many(usize),
    /// No safe match; `hint` shows the closest lines when there are any.
    Missing { hint: Option<String> },
}

/// Dashes, quotes and spaces that models and word processors swap for each other.
fn fold(c: char) -> char {
    match c {
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        '\u{2018}' | '\u{2019}' | '\u{201B}' => '\'',
        '\u{201C}' | '\u{201D}' | '\u{201F}' => '"',
        '\u{00A0}' | '\u{2002}'..='\u{200A}' | '\u{202F}' | '\u{3000}' => ' ',
        c => c,
    }
}

fn emit(out: &mut String, starts: &mut Vec<usize>, ends: &mut Vec<usize>, c: char, a: usize, b: usize) {
    for _ in 0..c.len_utf8() {
        starts.push(a);
        ends.push(b);
    }
    out.push(c);
}

/// `s` folded for comparison, with, for every byte of the result, where its character
/// starts and ends in `s`. Spaces and tabs before a line end (or the end of the text) and
/// the `\r` of a CRLF are dropped.
fn fold_text(s: &str) -> (String, Vec<usize>, Vec<usize>) {
    let mut out = String::with_capacity(s.len());
    let mut starts = Vec::with_capacity(s.len());
    let mut ends = Vec::with_capacity(s.len());
    let mut pending: Vec<(char, usize, usize)> = Vec::new();
    let mut it = s.char_indices().peekable();
    while let Some((i, ch)) = it.next() {
        let e = i + ch.len_utf8();
        let c = fold(ch);
        if c == ' ' || c == '\t' {
            pending.push((c, i, e));
            continue;
        }
        if c == '\r' && matches!(it.peek(), Some((_, '\n'))) {
            pending.clear();
            continue;
        }
        if c == '\n' {
            pending.clear();
        }
        for (pc, a, b) in pending.drain(..) {
            emit(&mut out, &mut starts, &mut ends, pc, a, b);
        }
        emit(&mut out, &mut starts, &mut ends, c, i, e);
    }
    (out, starts, ends)
}

fn key(line: &str) -> String {
    fold_text(line.trim()).0
}

fn indent_of(l: &str) -> &str {
    &l[..l.len() - l.trim_start_matches([' ', '\t']).len()]
}

#[derive(PartialEq)]
enum Shift {
    Same,
    Add(String),
    Remove(String),
}

fn shift_of(needle_indent: &str, file_indent: &str) -> Option<Shift> {
    if needle_indent == file_indent {
        Some(Shift::Same)
    } else if file_indent.len() > needle_indent.len() && file_indent.ends_with(needle_indent) {
        Some(Shift::Add(file_indent[..file_indent.len() - needle_indent.len()].to_string()))
    } else if needle_indent.len() > file_indent.len() && needle_indent.ends_with(file_indent) {
        Some(Shift::Remove(needle_indent[..needle_indent.len() - file_indent.len()].to_string()))
    } else {
        None
    }
}

/// `new` with its non-blank lines shifted the way the matched lines were; `None` when a
/// line cannot be shifted that way.
fn shifted(new: &str, shift: &Shift) -> Option<String> {
    let mut out = Vec::new();
    for l in new.split('\n') {
        if l.trim().is_empty() {
            out.push(l.to_string());
            continue;
        }
        match shift {
            Shift::Same => out.push(l.to_string()),
            Shift::Add(pad) => out.push(format!("{pad}{l}")),
            Shift::Remove(pad) => out.push(l.strip_prefix(pad.as_str())?.to_string()),
        }
    }
    Some(out.join("\n"))
}

/// How alike two folded lines are, 0..=1: the characters they share at both ends.
fn sim(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let (la, lb) = (a.chars().count(), b.chars().count());
    let m = la.max(lb);
    if m == 0 {
        return 1.0;
    }
    let p = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
    let s = a.chars().rev().zip(b.chars().rev()).take_while(|(x, y)| x == y).count();
    (p + s).min(la.min(lb)) as f32 / m as f32
}

/// The lines of the file that look most like `needle`, numbered, or `None` when nothing is close.
fn nearest(hay_keys: &[String], hay_text: &[&str], needle: &[&str]) -> Option<String> {
    let nkeys: Vec<String> = needle.iter().take(40).map(|l| key(l)).collect();
    let k0 = nkeys.iter().position(|k| !k.is_empty())?;
    let nonblank = nkeys.iter().filter(|k| !k.is_empty()).count();
    let mut cands: Vec<(f32, usize)> = hay_keys
        .iter()
        .enumerate()
        .map(|(j, k)| (sim(&nkeys[k0], k), j))
        .filter(|(s, _)| *s >= 0.5)
        .collect();
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    cands.truncate(5);
    let mut best: Option<(f32, usize)> = None;
    for (_, j) in cands {
        let i = j.saturating_sub(k0);
        let score: f32 = (0..nkeys.len())
            .filter(|&k| !nkeys[k].is_empty() && i + k < hay_keys.len())
            .map(|k| sim(&nkeys[k], &hay_keys[i + k]))
            .sum();
        if best.map_or(true, |(b, _)| score > b) {
            best = Some((score, i));
        }
    }
    let (score, i) = best?;
    if score / (nonblank as f32) < 0.5 {
        return None;
    }
    let last = (i + needle.len()).min(hay_text.len()).min(i + 20);
    let shown: Vec<String> = (i..last)
        .map(|n| {
            let t: String = hay_text[n].chars().take(300).collect();
            format!("{:>5}| {t}", n + 1)
        })
        .collect();
    Some(format!(
        "the closest text in the file is at lines {}-{}:\n{}\ncopy it exactly (indentation, dashes and quotes included), or replace those lines with replace_lines (start, end, expect)",
        i + 1,
        last,
        shown.join("\n")
    ))
}

pub fn locate(content: &str, old: &str, new: &str) -> Located {
    let crlf = content.contains("\r\n");
    let fit = |t: &str| -> String {
        if crlf {
            t.replace("\r\n", "\n").replace('\n', "\r\n")
        } else {
            t.to_string()
        }
    };

    // 1. the same text up to dashes, quotes, odd spaces, spaces at line ends and CRLF
    let (needle, _, _) = fold_text(old);
    if !needle.trim().is_empty() {
        let (hay, hs, he) = fold_text(content);
        let n = hay.matches(needle.as_str()).count();
        if n > 1 {
            return Located::Many(n);
        }
        if n == 1 {
            let i = hay.find(needle.as_str()).unwrap();
            return Located::One {
                start: hs[i],
                end: he[i + needle.len() - 1],
                new_text: fit(new),
                note: " (oldText matched after ignoring differences in dashes, quotes, spaces at line ends or line endings; the rest of the file is untouched)".into(),
            };
        }
    }

    // 2. whole lines, indentation ignored
    let mut spans: Vec<(usize, usize, &str)> = Vec::new(); // (start, end after the \n, text)
    let mut off = 0;
    for piece in content.split_inclusive('\n') {
        spans.push((off, off + piece.len(), piece.trim_end_matches(['\n', '\r'])));
        off += piece.len();
    }
    let hay_text: Vec<&str> = spans.iter().map(|s| s.2).collect();
    let hay_keys: Vec<String> = hay_text.iter().map(|l| key(l)).collect();
    let mut nl: Vec<&str> = old.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    let trailing_newline = nl.len() > 1 && nl.last() == Some(&"");
    if trailing_newline {
        nl.pop();
    }
    let n = nl.len();
    let nkeys: Vec<String> = nl.iter().map(|l| key(l)).collect();
    if nkeys.iter().all(|k| k.is_empty()) {
        return Located::Missing { hint: None };
    }
    let mut at: Vec<usize> = Vec::new();
    if n <= hay_keys.len() {
        for i in 0..=hay_keys.len() - n {
            if (0..n).all(|k| hay_keys[i + k] == nkeys[k]) {
                at.push(i);
            }
        }
    }
    if at.len() > 1 {
        return Located::Many(at.len());
    }
    if let Some(&i) = at.first() {
        let mut shift: Option<Shift> = None;
        let mut consistent = true;
        for k in 0..n {
            if nkeys[k].is_empty() {
                continue;
            }
            match shift_of(indent_of(nl[k]), indent_of(hay_text[i + k])) {
                Some(s) => match &shift {
                    None => shift = Some(s),
                    Some(prev) if *prev == s => {}
                    Some(_) => consistent = false,
                },
                None => consistent = false,
            }
        }
        if consistent {
            let shift = shift.unwrap_or(Shift::Same);
            if let Some(adj) = shifted(new, &shift) {
                let last = i + n - 1;
                let end = if trailing_newline { spans[last].1 } else { spans[last].0 + spans[last].2.len() };
                let how = match &shift {
                    Shift::Same => String::new(),
                    Shift::Add(p) => format!("; newText was indented {} more to fit the file", p.chars().count()),
                    Shift::Remove(p) => format!("; newText was indented {} less to fit the file", p.chars().count()),
                };
                return Located::One {
                    start: spans[i].0,
                    end,
                    new_text: fit(&adj),
                    note: format!(" (oldText matched line by line with a different indentation or dashes, quotes or spaces{how})"),
                };
            }
        }
    }

    // 3. nothing safe: show the closest lines
    Located::Missing {
        hint: nearest(&hay_keys, &hay_text, &nl),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(content: &str, old: &str, new: &str) -> Result<String, String> {
        match locate(content, old, new) {
            Located::One { start, end, new_text, .. } => Ok(format!("{}{}{}", &content[..start], new_text, &content[end..])),
            Located::Many(n) => Err(format!("many {n}")),
            Located::Missing { hint } => Err(format!("missing {}", hint.unwrap_or_default())),
        }
    }

    #[test]
    fn a_hyphen_finds_the_em_dash_and_the_rest_of_the_line_is_kept() {
        let file = "intro\nthe stack \u{2014} remove it\nend\n";
        let got = apply(file, "the stack - remove it", "the stack - gone").unwrap();
        assert_eq!(got, "intro\nthe stack - gone\nend\n");
    }

    #[test]
    fn curly_quotes_and_non_breaking_spaces_match_plain_ones() {
        let file = "say \u{201C}hi\u{201D}\u{00A0}now\n";
        assert_eq!(apply(file, "say \"hi\" now", "say \"yo\" now").unwrap(), "say \"yo\" now\n");
    }

    #[test]
    fn spaces_at_line_ends_and_crlf_do_not_matter_and_the_file_keeps_crlf() {
        let file = "a  \r\nb\t\r\nc\r\n";
        let got = apply(file, "a\nb", "A\nB").unwrap();
        assert_eq!(got, "A\r\nB\t\r\nc\r\n"); // the tab after b is outside the match and stays
    }

    #[test]
    fn indentation_one_space_off_is_matched_and_new_text_is_shifted_to_fit() {
        let file = "def f():\n         x = 1\n         y = 2\n    return 0\n";
        let old = "        x = 1\n        y = 2";
        let new = "        x = 3\n        y = 2\n\n        z = 4";
        let got = apply(file, old, new).unwrap();
        assert_eq!(got, "def f():\n         x = 3\n         y = 2\n\n         z = 4\n    return 0\n");
    }

    #[test]
    fn indentation_too_deep_in_old_text_is_removed_from_new_text() {
        let file = "if a:\n  b()\n  c()\n";
        let got = apply(file, "    b()\n    c()\n", "    b()\n    d()\n").unwrap();
        assert_eq!(got, "if a:\n  b()\n  d()\n");
    }

    #[test]
    fn lines_off_by_different_amounts_are_not_guessed_and_the_closest_lines_are_shown() {
        let file = "alpha\n    beta\n    gamma\nomega\n";
        match locate(file, "  alpha\n    beta\n  gamma", "x") {
            Located::Missing { hint: Some(h) } => {
                assert!(h.contains("closest text") && h.contains("    1| alpha") && h.contains("    3|     gamma"), "{h}");
            }
            _ => panic!("expected a hint"),
        }
    }

    #[test]
    fn two_places_after_folding_are_reported_as_ambiguous() {
        let file = "x \u{2014} y\nz\nx - y\n";
        assert!(matches!(locate(file, "x - y", "q"), Located::Many(2)));
    }

    #[test]
    fn unrelated_text_gets_no_hint() {
        match locate("one\ntwo\nthree\n", "completely different words", "x") {
            Located::Missing { hint } => assert!(hint.is_none()),
            _ => panic!("expected missing"),
        }
    }

    #[test]
    fn a_changed_word_shows_the_nearby_lines() {
        let file = "fn a() {\n    let total = 1;\n    total + 2\n}\n";
        match locate(file, "    let total = 1;\n    total + 3", "x") {
            Located::Missing { hint: Some(h) } => assert!(h.contains("lines 2-3"), "{h}"),
            _ => panic!("expected a hint"),
        }
    }
}
