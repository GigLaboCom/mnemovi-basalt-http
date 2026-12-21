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

impl Summary {
    /// The pre-tokenizer's name, when it is one this build splits text by and
    /// no normalizer is asked for. Checked whether or not the server itself
    /// tokenizes: a model that says another rule is another model.
    ///
    /// # Errors
    /// A pre-tokenizer or a normalizer this build does not have.
    pub(crate) fn check(&self) -> Result<&str> {
        let pre = self.pre.as_deref().unwrap_or("qwen35");
        ensure!(matches!(pre, "qwen35" | "qwen4"), "the pre-tokenizer {pre:?} is not one this build splits text by");
        let normalizer = self.normalizer.as_deref().unwrap_or_default();
        ensure!(normalizer.is_empty(), "the tokenizer asks for a normalizer this build does not have: {normalizer:?}");
        Ok(pre)
    }
}

pub struct Tokenizer {
    /// A pair's rank and what it merges into.
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_ids: [u32; 256],
    /// The ordinary tokens by the bytes they stand for, where a piece that is
    /// a token as it stands is that token (`qwen4`); empty otherwise.
    whole_ids: HashMap<Vec<u8>, u32>,
    /// Control and user-defined tokens by their spelling.
    marker_ids: HashMap<String, u32>,
    split: Regex,
    /// The spellings of `marker_ids`, the longest first: what markup is read by.
    markers: Regex,
}

impl Tokenizer {
    /// # Errors
    /// A pre-tokenizer or a normalizer this build does not have, ids that are
    /// not `0..` the vocabulary's length each once, a type list of another
    /// length, a merge line that is not two of the vocabulary's tokens or
    /// repeats a pair, a byte with no token, no control token.
    pub fn new(ids: HashMap<String, u32>, types: &[u64], merges: &str, summary: &Summary) -> Result<Tokenizer> {
        let pre = summary.check()?;
        ensure!(
            types.len() == ids.len(),
            "token_type.json gives {} types for the {} tokens of vocab.json",
            types.len(),
            ids.len()
        );
        let mut seen = vec![false; ids.len()];
        for &id in ids.values() {
            let slot =
                seen.get_mut(id as usize).with_context(|| format!("the token id {id} is outside the vocabulary"))?;
            ensure!(!std::mem::replace(slot, true), "two tokens share the id {id}");
        }

        // One pair a line, by rank, as both engines' own readers take them: two
        // tokens and one space between, each pair once.
        let mut ranked = HashMap::new();
        for (line, merge) in merges.lines().enumerate().filter(|(_, merge)| !merge.is_empty()) {
            let pair = merge.split_once(' ').filter(|(_, right)| !right.contains(' ')).and_then(|(left, right)| {
                Some((*ids.get(left)?, *ids.get(right)?, *ids.get(&format!("{left}{right}"))?))
            });
            let (left, right, merged) =
                pair.with_context(|| format!("merge {} is not a pair of the vocabulary's tokens", line + 1))?;
            let rank = u32::try_from(ranked.len())?;
            ensure!(
                ranked.insert((left, right), (rank, merged)).is_none(),
                "merge {} repeats an earlier pair",
                line + 1
            );
        }

        let alphabet = byte_alphabet();
        let mut byte_ids = [0; 256];
        for (spelled, byte) in &alphabet {
            byte_ids[usize::from(*byte)] = *ids
                .get(spelled.encode_utf8(&mut [0; 4]))
                .with_context(|| format!("the vocabulary has no token for the byte {byte:#04x}"))?;
        }

        let is_marker = |id: u32| matches!(types.get(id as usize), Some(&(CONTROL | USER_DEFINED)));
        // A token spelled outside the byte alphabet stands for no bytes a piece
        // can be, and so is never one as it stands.
        let whole_ids = if pre == "qwen4" || summary.ignore_merges {
            ids.iter()
                .filter(|(_, id)| !is_marker(**id))
                .filter_map(|(token, id)| {
                    let bytes = token.chars().map(|c| alphabet.get(&c).copied()).collect::<Option<Vec<u8>>>()?;
                    Some((bytes, *id))
                })
                .collect()
        } else {
            HashMap::new()
        };
        let marker_ids: HashMap<String, u32> = ids.into_iter().filter(|(_, id)| is_marker(*id)).collect();
        ensure!(!marker_ids.is_empty(), "the vocabulary names no control tokens");
        let mut markers: Vec<&str> = marker_ids.keys().map(String::as_str).collect();
        markers.sort_unstable_by_key(|token| std::cmp::Reverse(token.len()));
        let markers: Vec<String> = markers.into_iter().map(regex::escape).collect();
        Ok(Tokenizer {
            merges: ranked,
            byte_ids,
            whole_ids,
            split: Regex::new(QWEN35_SPLIT)?,
            markers: Regex::new(&markers.join("|"))?,
            marker_ids,
        })
    }

    /// The id of a control or user-defined token by its spelling; never of an
    /// ordinary token that happens to be spelled so.
    pub fn marker(&self, spelling: &str) -> Option<u32> {
        self.marker_ids.get(spelling).copied()
    }

    /// The ids of `text` that is data from end to end, as a message's own
    /// words are: no marker is read in it.
    pub fn data(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 1);
        self.text(text, &mut ids);
        ids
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
            ids.push(self.marker_ids[marker.as_str()]);
            at = marker.end();
        }
        self.text(&text[at..], ids);
    }

    fn text(&self, text: &str, ids: &mut Vec<u32>) {
        for piece in self.pieces(text) {
            match self.token(piece) {
                Some(id) => ids.push(id),
                None => self.merge(piece.bytes().map(|byte| self.byte_ids[usize::from(byte)]).collect(), ids),
            }
        }
    }

    /// The ordinary token `piece` is as it stands, where that counts (`qwen4`).
    fn token(&self, piece: &str) -> Option<u32> {
        self.whole_ids.get(piece.as_bytes()).copied()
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

    /// The rank of a pair and what it merges into, if it merges.
    fn ranked(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        #[cfg(test)]
        tests::LOOKED_UP.with(|pairs| pairs.set(pairs.get() + 1));
        self.merges.get(&(left, right)).copied()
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
            self.ranked(a, b).map(|(rank, merged)| std::cmp::Reverse((rank, left, a, b, merged)))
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

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    thread_local! {
        /// How many pairs this thread's merges have looked up.
        pub static LOOKED_UP: Cell<usize> = const { Cell::new(0) };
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

    const MERGES: [(&str, &str); 11] = [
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

    /// `@@` and `§§` are each one piece to the pre-tokenizer.
    const MARKERS: [(&str, u64); 5] = [
        ("<|im_end|>", CONTROL),
        ("<|im_end|>+", CONTROL),
        ("<think>", USER_DEFINED),
        ("@@", CONTROL),
        ("§§", USER_DEFINED),
    ];

    /// The byte alphabet (a byte's id is the byte), a few merges, a token no
    /// merge makes, and markers, with their types; an id is a place in this.
    fn tokens() -> Vec<(String, u64)> {
        let mut tokens: Vec<(String, u64)> = (0..=255).map(|byte| (spell(byte).to_string(), 1)).collect();
        tokens.extend(MERGES.iter().map(|(left, right)| (format!("{left}{right}"), 1)));
        tokens.push(("xyz".to_owned(), 1));
        tokens.extend(MARKERS.iter().map(|(marker, kind)| ((*marker).to_owned(), *kind)));
        tokens
    }

    fn id(token: &str) -> u32 {
        u32::try_from(tokens().iter().position(|(spelled, _)| spelled == token).unwrap()).unwrap()
    }

    fn vocabulary(tokens: Vec<(String, u64)>) -> (HashMap<String, u32>, Vec<u64>) {
        let types = tokens.iter().map(|(_, kind)| *kind).collect();
        (tokens.into_iter().map(|(token, _)| token).zip(0..).collect(), types)
    }

    fn qwen(pre: &str) -> Summary {
        Summary { pre: Some(pre.to_owned()), ..Summary::default() }
    }

    fn tiny(pre: &str) -> Tokenizer {
        let (ids, types) = vocabulary(tokens());
        let merges: String = MERGES.iter().map(|(left, right)| format!("{left} {right}\n")).collect();
        Tokenizer::new(ids, &types, &merges, &qwen(pre)).unwrap()
    }

    fn text(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        tokenizer.text(text, &mut ids);
        ids
    }

    #[test]
    fn merges_go_by_rank_not_by_position() {
        let tokenizer = tiny("qwen35");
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
        assert_eq!(text(&qwen4, "xyz"), [id("xyz")]);
        assert_eq!(text(&qwen35, "xyz").len(), 3);
        assert_eq!(text(&qwen4, "Hello world"), text(&qwen35, "Hello world"));
        // A token is found by the bytes it stands for, not by how it is spelled.
        assert_eq!(text(&qwen4, " world"), [id("Ġworld")]);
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

    /// Strata's reference (`strata_tokenizer.py`, `_encode_plain`) takes such
    /// a piece whole under `qwen4`, marker or not; Basalt's does not, nor this.
    #[test]
    fn a_single_piece_marker_stays_bytes_in_data_under_qwen4() {
        let tokenizer = tiny("qwen4");
        for marker in ["@@", "§§"] {
            assert_eq!(tokenizer.pieces(marker), [marker]);
            let markup = Prompt { text: marker.to_owned(), ..Prompt::default() };
            assert_eq!(tokenizer.encode(&markup), [tokenizer.marker(marker).unwrap()]);
            let bytes: Vec<u32> = marker.bytes().map(u32::from).collect();
            let data = Prompt { text: marker.to_owned(), plain: vec![(0, marker.len())], cuts: Vec::new() };
            assert_eq!(tokenizer.encode(&data), bytes);
            assert_eq!(tokenizer.data(marker), bytes);
        }
    }

    #[test]
    fn another_models_rule_is_refused_by_name() {
        let refused = |summary: Summary, merges: &str| {
            let ids = (0..=255).map(|byte| (spell(byte).to_string(), u32::from(byte))).collect();
            let mut types = vec![1; 256];
            types[0] = CONTROL;
            Tokenizer::new(ids, &types, merges, &summary).err().unwrap().to_string()
        };
        assert!(refused(qwen("llama3"), "").contains("llama3"));
        assert!(refused(Summary { normalizer: Some("nfc".to_owned()), ..qwen("qwen4") }, "").contains("nfc"));
        assert!(refused(qwen("qwen4"), "a b\n").contains("merge 1"));
    }

    #[test]
    fn broken_vocabularies_and_duplicate_merges_are_refused() {
        let refused = |ids: HashMap<String, u32>, types: &[u64], merges: &str| {
            Tokenizer::new(ids, types, merges, &qwen("qwen4")).err().expect("refused").to_string()
        };
        let (ids, types) = vocabulary(tokens());
        assert!(Tokenizer::new(ids.clone(), &types, "H e\nl l\n", &qwen("qwen4")).is_ok());

        assert!(refused(ids.clone(), &types[1..], "").contains("token_type.json gives"));
        let mut outside = ids.clone();
        outside.insert("xyz".to_owned(), 9999);
        assert!(refused(outside, &types, "").contains("outside"));
        let mut shared = ids.clone();
        shared.insert("xyz".to_owned(), 0);
        assert!(refused(shared, &types, "").contains("share the id 0"));

        for merges in ["H\n", "H e l\n", "H  e\n", " He\n", "H e\nl l\nH\n"] {
            let line = merges.lines().count();
            assert!(
                refused(ids.clone(), &types, merges).contains(&format!("merge {line} is not a pair")),
                "{merges:?}"
            );
        }
        assert!(refused(ids.clone(), &types, "H e\nl l\nH e\n").contains("merge 3 repeats"));

        let mut no_byte = tokens();
        no_byte[0].0 = "zz".to_owned();
        let (no_byte, types) = vocabulary(no_byte);
        assert!(refused(no_byte, &types, "").contains("byte 0x00"));
        let (ids, types) = vocabulary(tokens().into_iter().map(|(token, _)| (token, 1)).collect());
        assert!(refused(ids, &types, "").contains("no control tokens"));
    }

    /// The work is counted, not timed: a count is the same on every machine.
    /// Each pair of the piece is looked up once, and each merge makes at most
    /// two new ones. Reading the piece again after a merge would look up its
    /// pairs again: some five hundred times as many for the shortest one here.
    #[test]
    fn the_work_on_a_long_piece_grows_with_its_length() {
        // a, aa, aaaa, … 1024 a's: a long run is merged level by level.
        let mut tokens: Vec<(String, u64)> = (0..=255).map(|byte| (spell(byte).to_string(), 1)).collect();
        let mut merges = String::new();
        for level in 0..10 {
            let half = "a".repeat(1 << level);
            merges.push_str(&format!("{half} {half}\n"));
            tokens.push((half.repeat(2), 1));
        }
        tokens.push(("<|im_end|>".to_owned(), CONTROL));
        let top = u32::try_from(tokens.len() - 2).unwrap();
        let (ids, types) = vocabulary(tokens);
        let tokenizer = Tokenizer::new(ids, &types, &merges, &qwen("qwen35")).unwrap();
        for kib in [1, 10, 100] {
            let length = kib << 10;
            LOOKED_UP.set(0);
            assert_eq!(tokenizer.data(&"a".repeat(length)), vec![top; kib]);
            let pairs = LOOKED_UP.get();
            assert!((length - 1..3 * length).contains(&pairs), "{length} bytes, {pairs} pairs looked up");
        }
    }
}
