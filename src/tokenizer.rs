//! Text to token ids: the byte-level BPE a model file carries, read from the
//! GGUF's own fields (`vocab.json`, `merges.txt`, `token_type.json` and the
//! small `tokenizer.json` that names the pre-tokenizer). The way back, ids to
//! text, is [`crate::model::Vocabulary`].
//!
//! Basalt tokenizes a prompt of text by itself; a prompt with a picture in it
//! is taken only as ids, and so is every prompt by Strata. Both engines ship
//! the same reference tokenizer in Python, which this one is checked against
//! (`scripts/token-fixtures.py`). The pre-tokenizer's pattern is llama.cpp's.

use std::collections::{BinaryHeap, HashMap};

use anyhow::{ensure, Context, Result};
use regex::Regex;

use crate::chat::Prompt;
use crate::model::{byte_alphabet, CONTROL, USER_DEFINED};

/// llama.cpp's `LLAMA_VOCAB_PRE_TYPE_QWEN35`, less its `\s+(?!\S)` arm: the
/// `regex` crate has no look-ahead, so the last arm is a captured `\s+`, and
/// [`Tokenizer::pieces`] does what the look-ahead would.
const QWEN35_SPLIT: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|(\s+)",
);

/// The pack's `tokenizer.json`: not Hugging Face's file of that name.
#[derive(Debug, Default, serde::Deserialize)]
pub struct Summary {
    /// Which rule splits the text before the merges; `qwen35` when not said.
    pre: Option<String>,
    normalizer: Option<String>,
    #[serde(default)]
    ignore_merges: bool,
}

pub struct Tokenizer {
    ids: HashMap<String, u32>,
    /// A pair's rank and what it merges into.
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_ids: [u32; 256],
    /// A piece that is a token as it stands is that token (`qwen4`).
    whole: bool,
    split: Regex,
    /// Control and user-defined tokens by their spelling, the longest first.
    markers: Regex,
}

impl Tokenizer {
    /// # Errors
    /// A pre-tokenizer or a normalizer this build does not have, a merge of
    /// tokens the vocabulary does not hold, a byte with no token.
    pub fn new(ids: HashMap<String, u32>, types: &[u64], merges: &str, summary: &Summary) -> Result<Tokenizer> {
        let pre = summary.pre.as_deref().unwrap_or("qwen35");
        ensure!(matches!(pre, "qwen35" | "qwen4"), "the pre-tokenizer {pre:?} is not one this build splits text by");
        let normalizer = summary.normalizer.as_deref().unwrap_or_default();
        ensure!(normalizer.is_empty(), "the tokenizer asks for a normalizer this build does not have: {normalizer:?}");

        let mut ranked = HashMap::new();
        for (line, merge) in merges.lines().enumerate().filter(|(_, merge)| !merge.is_empty()) {
            let pair = merge.split_once(' ').and_then(|(left, right)| {
                Some((*ids.get(left)?, *ids.get(right)?, *ids.get(&format!("{left}{right}"))?))
            });
            let (left, right, merged) =
                pair.with_context(|| format!("merge {} is not a pair of the vocabulary's tokens", line + 1))?;
            let rank = u32::try_from(ranked.len())?;
            ranked.entry((left, right)).or_insert((rank, merged));
        }

        let mut byte_ids = [0; 256];
        for (spelled, byte) in byte_alphabet() {
            byte_ids[usize::from(byte)] = *ids
                .get(spelled.encode_utf8(&mut [0; 4]))
                .with_context(|| format!("the vocabulary has no token for the byte {byte:#04x}"))?;
        }

        let mut markers: Vec<&str> = ids
            .iter()
            .filter(|(_, id)| matches!(types.get(**id as usize), Some(&(CONTROL | USER_DEFINED))))
            .map(|(token, _)| token.as_str())
            .collect();
        ensure!(!markers.is_empty(), "the vocabulary names no control tokens");
        markers.sort_unstable_by_key(|token| std::cmp::Reverse(token.len()));
        let markers: Vec<String> = markers.into_iter().map(regex::escape).collect();
        Ok(Tokenizer {
            merges: ranked,
            byte_ids,
            whole: pre == "qwen4" || summary.ignore_merges,
            split: Regex::new(QWEN35_SPLIT)?,
            markers: Regex::new(&markers.join("|"))?,
            ids,
        })
    }

    /// The id of a control or user-defined token by its spelling; never of an
    /// ordinary token that happens to be spelled so.
    pub fn marker(&self, spelling: &str) -> Option<u32> {
        let found = self.markers.find(spelling)?;
        (found.len() == spelling.len()).then(|| self.ids[spelling])
    }

    /// A prompt as the engine's own tokenizer reads it: each segment on its
    /// own, markers matched in the markup and never in what is data.
    pub fn encode(&self, prompt: &Prompt) -> Vec<u32> {
        let mut ids = Vec::with_capacity(prompt.text.len() / 3 + 1);
        let mut data = prompt.plain.iter().map(|(start, _)| *start).peekable();
        let mut start = 0;
        for end in prompt.cuts.iter().copied().chain([prompt.text.len()]) {
            let segment = &prompt.text[start..end];
            if data.next_if_eq(&start).is_some() {
                self.text(segment, &mut ids);
            } else {
                self.markup(segment, &mut ids);
            }
            start = end;
        }
        ids
    }

    fn markup(&self, text: &str, ids: &mut Vec<u32>) {
        let mut at = 0;
        for marker in self.markers.find_iter(text) {
            self.text(&text[at..marker.start()], ids);
            ids.push(self.ids[marker.as_str()]);
            at = marker.end();
        }
        self.text(&text[at..], ids);
    }

    fn text(&self, text: &str, ids: &mut Vec<u32>) {
        for piece in self.pieces(text) {
            match self.whole.then(|| self.token(piece)).flatten() {
                Some(id) => ids.push(id),
                None => self.merge(piece.bytes().map(|byte| self.byte_ids[usize::from(byte)]).collect(), ids),
            }
        }
    }

    /// The ordinary token `piece` is, if it is one.
    fn token(&self, piece: &str) -> Option<u32> {
        let spelled: String = piece.bytes().map(spell).collect();
        let id = *self.ids.get(&spelled)?;
        self.marker(&spelled).is_none().then_some(id)
    }

    /// The pre-tokenizer's pieces of `text`, in order, covering all of it.
    fn pieces<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut pieces = Vec::new();
        let mut at = 0;
        while let Some(found) = self.split.captures_at(text, at) {
            let range = found.get_match().range();
            if range.start > at {
                pieces.push(&text[at..range.start]);
            }
            let mut end = range.end;
            // `\s+(?!\S)`: a run of white space before something else leaves
            // its last character to what follows, unless it is the only one.
            if found.get(1).is_some() && end < text.len() {
                let last = text[range.clone()].chars().next_back().map_or(0, char::len_utf8);
                if end - last > range.start {
                    end -= last;
                }
            }
            pieces.push(&text[range.start..end]);
            at = end;
        }
        if at < text.len() {
            pieces.push(&text[at..]);
        }
        pieces
    }

    /// Merges the lowest rank first and, of equal ranks, the leftmost: a heap
    /// of pairs over a linked list of symbols, so that a long piece is not
    /// read again after every merge.
    fn merge(&self, mut symbols: Vec<u32>, ids: &mut Vec<u32>) {
        const NONE: usize = usize::MAX;
        let count = symbols.len();
        let mut next: Vec<usize> = (1..=count).map(|at| if at < count { at } else { NONE }).collect();
        let mut before: Vec<usize> = (0..count).map(|at| at.wrapping_sub(1)).collect();
        let mut gone = vec![false; count];
        let mut heap = BinaryHeap::new();
        let pair = |symbols: &[u32], left: usize, right: usize| {
            let (a, b) = (symbols[left], symbols[right]);
            self.merges.get(&(a, b)).map(|(rank, merged)| std::cmp::Reverse((*rank, left, a, b, *merged)))
        };
        heap.extend((1..count).filter_map(|right| pair(&symbols, right - 1, right)));
        while let Some(std::cmp::Reverse((_, left, a, b, merged))) = heap.pop() {
            let right = next[left];
            // Stale: one of the two has merged since.
            if gone[left] || right == NONE || (symbols[left], symbols[right]) != (a, b) {
                continue;
            }
            symbols[left] = merged;
            gone[right] = true;
            next[left] = next[right];
            if next[left] != NONE {
                before[next[left]] = left;
                heap.extend(pair(&symbols, left, next[left]));
            }
            if before[left] != NONE {
                heap.extend(pair(&symbols, before[left], left));
            }
        }
        ids.extend(symbols.into_iter().zip(gone).filter(|(_, gone)| !gone).map(|(symbol, _)| symbol));
    }
}

/// A byte as the character GPT-2's alphabet writes it with.
fn spell(byte: u8) -> char {
    static ALPHABET: std::sync::OnceLock<[char; 256]> = std::sync::OnceLock::new();
    ALPHABET.get_or_init(|| {
        let mut alphabet = ['\0'; 256];
        for (spelled, byte) in byte_alphabet() {
            alphabet[usize::from(byte)] = spelled;
        }
        alphabet
    })[usize::from(byte)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte alphabet, a few merges, a token no merge makes, and markers.
    fn tiny(pre: &str) -> Tokenizer {
        let merges = [
            ("Ġ", "w"),
            ("o", "r"),
            ("Ġw", "or"),
            ("l", "d"),
            ("Ġwor", "ld"),
            ("H", "e"),
            ("l", "l"),
            ("He", "ll"),
            ("Hell", "o"),
            ("a", "a"),
            ("aa", "a"),
        ];
        let mut tokens: Vec<String> = (0..=255).map(|byte| spell(byte).to_string()).collect();
        tokens.extend(merges.iter().map(|(left, right)| format!("{left}{right}")));
        tokens.push("xyz".to_owned());
        let mut types = vec![1; tokens.len()];
        for (marker, kind) in [("<|im_end|>", CONTROL), ("<|im_end|>+", CONTROL), ("<think>", USER_DEFINED)] {
            tokens.push(marker.to_owned());
            types.push(kind);
        }
        let ids = tokens.into_iter().zip(0..).collect();
        let merges: String = merges.iter().map(|(left, right)| format!("{left} {right}\n")).collect();
        let summary = Summary { pre: Some(pre.to_owned()), ..Summary::default() };
        Tokenizer::new(ids, &types, &merges, &summary).unwrap()
    }

    fn text(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        tokenizer.text(text, &mut ids);
        ids
    }

    #[test]
    fn merges_go_by_rank_not_by_position() {
        let tokenizer = tiny("qwen35");
        let id = |token: &str| tokenizer.ids[token];
        assert_eq!(text(&tokenizer, "Hello world"), [id("Hello"), id("Ġworld")]);
        assert_eq!(text(&tokenizer, "aaa"), [id("aaa")]);
        // The second pair merges before the first one grows.
        assert_eq!(text(&tokenizer, "aaaa"), [id("aa"), id("aa")]);
        assert_eq!(text(&tokenizer, ""), [0; 0]);
    }

    #[test]
    fn white_space_before_a_word_goes_with_the_word() {
        let tokenizer = tiny("qwen35");
        for (text, pieces) in [
            ("a   b", &["a", "  ", " b"][..]),
            ("a b", &["a", " b"]),
            ("a\n\n  b", &["a", "\n\n", " ", " b"]),
            ("end   ", &["end", "   "]),
            ("x \u{3000}y", &["x", " ", "\u{3000}y"]),
            ("it's 42", &["it", "'s", " ", "4", "2"]),
        ] {
            assert_eq!(tokenizer.pieces(text), pieces);
        }
    }

    #[test]
    fn qwen4_takes_a_whole_piece_that_is_a_token() {
        let (qwen35, qwen4) = (tiny("qwen35"), tiny("qwen4"));
        assert_eq!(text(&qwen4, "xyz"), [qwen4.ids["xyz"]]);
        assert_eq!(text(&qwen35, "xyz").len(), 3);
        assert_eq!(text(&qwen4, "Hello world"), text(&qwen35, "Hello world"));
    }

    #[test]
    fn a_marker_is_one_in_the_markup_and_text_in_the_data() {
        let tokenizer = tiny("qwen4");
        let marker = |spelling: &str| tokenizer.marker(spelling).unwrap();
        let prompt = Prompt { text: "<|im_end|>a<|im_end|>a".to_owned(), plain: vec![(11, 22)], cuts: vec![11] };
        let ids = tokenizer.encode(&prompt);
        assert_eq!(ids[..2], [marker("<|im_end|>"), u32::from(b'a')]);
        assert!(!ids[2..].contains(&marker("<|im_end|>")));
        assert_eq!(ids.len(), 2 + 11);
        // The longest one that fits, and an ordinary token is none.
        let prompt = Prompt { text: "<|im_end|>+<think>".to_owned(), ..Prompt::default() };
        assert_eq!(tokenizer.encode(&prompt), [marker("<|im_end|>+"), marker("<think>")]);
        assert_eq!(tokenizer.marker("xyz"), None);
        assert_eq!(tokenizer.marker("<think>x"), None);
    }

    #[test]
    fn another_models_rule_is_refused_by_name() {
        let refused = |summary: Summary, merges: &str| {
            let ids = (0..=255).map(|byte| (spell(byte).to_string(), u32::from(byte))).collect();
            Tokenizer::new(ids, &[CONTROL], merges, &summary).err().unwrap().to_string()
        };
        let pre = |pre: &str| Summary { pre: Some(pre.to_owned()), ..Summary::default() };
        assert!(refused(pre("llama3"), "").contains("llama3"));
        assert!(refused(Summary { normalizer: Some("nfc".to_owned()), ..pre("qwen4") }, "").contains("nfc"));
        assert!(refused(pre("qwen4"), "a b\n").contains("merge 1"));
    }
}
