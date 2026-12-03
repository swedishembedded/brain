// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reading structured codes -
// number plates, serial numbers, part numbers - with the format they must
// follow enforced at decoding for its clients. If your team needs expertise in
// constrained text recognition then you can procure our services by sending an
// email to info@swedishembedded.com.

//! A positional text grammar: alternatives of character classes, `L` a letter,
//! `N` a digit, `A` either (`LLLNNNN|LLLNLNN` is a Brazilian plate, grey or
//! Mercosur). It constrains CTC beam search: a class is allowed after a prefix
//! only when some alternative still fits, and a reading is accepted only when
//! it fits one whole.

/// The alternatives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grammar(Vec<Vec<u8>>);

fn fits(class: u8, c: char) -> bool {
    match class {
        b'L' => c.is_alphabetic(),
        b'N' => c.is_ascii_digit(),
        _ => c.is_alphanumeric(),
    }
}

impl Grammar {
    pub fn parse(spec: &str) -> Result<Grammar, String> {
        let alts: Vec<Vec<u8>> = spec.split('|').map(|a| a.trim().as_bytes().to_vec()).collect();
        if alts.iter().any(|a| a.is_empty() || a.iter().any(|b| !matches!(b, b'L' | b'N' | b'A'))) {
            return Err(format!("grammar {spec:?}: each alternative is a non-empty run of L (letter), N (digit) and A (either), separated by |"));
        }
        Ok(Grammar(alts))
    }

    fn consistent(alt: &[u8], prefix: &[char]) -> bool {
        prefix.len() <= alt.len() && prefix.iter().zip(alt).all(|(&c, &k)| fits(k, c))
    }

    /// Whether `next` may follow `prefix`.
    pub fn allows(&self, prefix: &[char], next: char) -> bool {
        self.allows_by(prefix.len(), |i| prefix[i], next)
    }

    /// [`Self::allows`] of a prefix of `len` characters read through `at`, so a beam search over class ids asks
    /// without building the prefix's string on every step.
    pub fn allows_by(&self, len: usize, at: impl Fn(usize) -> char, next: char) -> bool {
        self.0.iter().any(|alt| len < alt.len() && (0..len).all(|i| fits(alt[i], at(i))) && fits(alt[len], next))
    }

    /// Whether `text` is one whole alternative.
    pub fn accepts(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        self.0.iter().any(|alt| alt.len() == chars.len() && Self::consistent(alt, &chars))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_brazilian_grammar_allows_and_accepts_both_layouts_only() {
        let g = Grammar::parse("LLLNNNN|LLLNLNN").unwrap();
        assert!(g.accepts("ABC1234") && g.accepts("ABC1D23"));
        assert!(!g.accepts("AB1234") && !g.accepts("0BC1234") && !g.accepts("ABC12345"));
        let p: Vec<char> = "ABC1".chars().collect();
        assert!(g.allows(&p, '2') && g.allows(&p, 'D'));
        assert!(!g.allows(&p[..2], '7'));
        assert!(Grammar::parse("LLX").is_err());
    }

    /// Asking with the prefix read through a lookup (no prefix string built) answers as asking with the prefix.
    #[test]
    fn allowing_by_lookup_agrees_with_allowing_by_prefix() {
        let g = Grammar::parse("LLLNNNN|LLLNLNN").unwrap();
        let alphabet: Vec<char> = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ".chars().collect();
        for prefix in ["", "A", "AB", "ABC", "ABC1", "ABC1D", "AB1", "ABC12", "ABC1234"] {
            let p: Vec<char> = prefix.chars().collect();
            for &next in &alphabet {
                assert_eq!(g.allows_by(p.len(), |i| p[i], next), g.allows(&p, next), "{prefix:?} then {next}");
            }
        }
    }
}
