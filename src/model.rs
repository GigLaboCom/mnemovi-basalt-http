//! What the server needs of a model beside the engine that runs it: the bytes
//! each token stands for, its own sampling defaults, and its tokenizer where a
//! prompt is sent as ids. Where the files come from is the engine's matter:
//! [`crate::pack`] reads Basalt's.

use std::collections::HashMap;

use anyhow::{ensure, Context, Result};

use crate::tokenizer::{Summary, Tokenizer};

/// GGUF token types: a control token is never text, a user-defined one is its
/// own spelling.
pub const CONTROL: u64 = 3;
pub const USER_DEFINED: u64 = 4;

pub struct Model {
    pub vocabulary: Vocabulary,
    /// Not there when the engine reads every prompt it gets as text.
    pub tokenizer: Option<Tokenizer>,
    pub sampling: SamplingDefaults,
    /// The engine tokenizes a prompt of text by itself (`GENT`).
    pub text: bool,
    /// The engine reads pictures (`ENC`, `GENI`).
    pub vision: bool,
}

impl Model {
    /// # Errors
    /// Files that do not fit together, or a tokenizer this build does not
    /// have, whether or not the server itself tokenizes.
    pub fn new(files: &Files, sampling: SamplingDefaults, text: bool, vision: bool) -> Result<Model> {
        let vocab: HashMap<String, u32> = serde_json::from_slice(&files.vocab).context("vocab.json does not read")?;
        let types: Vec<u64> = serde_json::from_slice(&files.types).context("token_type.json does not read")?;
        let summary: Summary = serde_json::from_slice(&files.summary).context("tokenizer.json does not read")?;
        summary.check()?;
        let vocabulary = Vocabulary::new(&vocab, &types)?;
        let tokenizer = if vision || !text {
            let merges = std::str::from_utf8(&files.merges).context("merges.txt is not UTF-8")?;
            Some(Tokenizer::new(vocab, &types, merges, &summary)?)
        } else {
            None
        };
        Ok(Model { vocabulary, tokenizer, sampling, text, vision })
    }
}

/// The tokenizer's files as Basalt and Strata keep them, after the GGUF's fields.
pub struct Files {
    /// `vocab.json`: a token's spelling to its id.
    pub vocab: Vec<u8>,
    /// `token_type.json`: the GGUF type of each id.
    pub types: Vec<u8>,
    /// `merges.txt`: a pair a line, by rank.
    pub merges: Vec<u8>,
    /// `tokenizer.json`: the pre-tokenizer's name. Not Hugging Face's file.
    pub summary: Vec<u8>,
}

/// What a request's own fields override.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub min_p: Option<f64>,
}

/// Every token's bytes, end to end, with where each one ends.
pub struct Vocabulary {
    bytes: Vec<u8>,
    ends: Vec<usize>,
}

impl Vocabulary {
    fn new(vocab: &HashMap<String, u32>, types: &[u64]) -> Result<Vocabulary> {
        // A short list would leave the last tokens, `<|im_end|>` among them,
        // ordinary text: read in a message, written out in an answer.
        ensure!(
            types.len() == vocab.len(),
            "token_type.json gives {} types for the {} tokens of vocab.json",
            types.len(),
            vocab.len()
        );
        let mut tokens = vec![None; vocab.len()];
        for (token, id) in vocab {
            let slot = tokens.get_mut(*id as usize).context("a token id outside the vocabulary")?;
            ensure!(slot.replace(token.as_str()).is_none(), "two tokens share the id {id}");
        }
        let alphabet = byte_alphabet();
        let (mut bytes, mut ends) = (Vec::new(), Vec::with_capacity(tokens.len()));
        for (id, token) in tokens.into_iter().enumerate() {
            let token = token.unwrap_or_default();
            match types.get(id) {
                Some(&CONTROL) => {}
                Some(&USER_DEFINED) => bytes.extend_from_slice(token.as_bytes()),
                _ => match token.chars().map(|c| alphabet.get(&c).copied()).collect::<Option<Vec<u8>>>() {
                    Some(raw) => bytes.extend(raw),
                    // A character outside the alphabet: the spelling itself.
                    None => bytes.extend_from_slice(token.as_bytes()),
                },
            }
            ends.push(bytes.len());
        }
        Ok(Vocabulary { bytes, ends })
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// The bytes `id` stands for: none for a control token or an unknown id.
    pub fn bytes(&self, id: u32) -> &[u8] {
        let id = id as usize;
        let Some(&end) = self.ends.get(id) else {
            return &[];
        };
        let start = id.checked_sub(1).map_or(0, |before| self.ends[before]);
        &self.bytes[start..end]
    }
}

/// The GPT-2 byte alphabet, from its printable character back to the byte:
/// 33..=126, 161..=172 and 174..=255 are themselves, the other 68 bytes are
/// shifted past 255 in order.
pub fn byte_alphabet() -> HashMap<char, u8> {
    let mut shifted = 255;
    (0..=255u8)
        .filter_map(|byte| {
            let code = if matches!(byte, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
                u32::from(byte)
            } else {
                shifted += 1;
                shifted
            };
            Some((char::from_u32(code)?, byte))
        })
        .collect()
}

/// Tokens back to text as they come: a character cut between two tokens waits
/// for its last byte; bytes that can never be UTF-8 become U+FFFD.
#[derive(Default)]
pub struct Detokenizer {
    pending: Vec<u8>,
}

impl Detokenizer {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    text.push_str(valid);
                    self.pending.clear();
                    return text;
                }
                Err(error) => {
                    let good = error.valid_up_to();
                    text.push_str(&String::from_utf8_lossy(&self.pending[..good]));
                    let Some(bad) = error.error_len() else {
                        self.pending.drain(..good);
                        return text;
                    };
                    text.push('\u{fffd}');
                    self.pending.drain(..good + bad);
                }
            }
        }
    }

    /// What is still held when the answer ends: half a character.
    pub fn finish(&mut self) -> &'static str {
        if std::mem::take(&mut self.pending).is_empty() {
            ""
        } else {
            "\u{fffd}"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_character_cut_between_tokens_waits_for_its_last_byte() {
        let mut text = Detokenizer::default();
        let word = "Привет 🙂".as_bytes();
        let pieces: String = word.iter().map(|byte| text.push(&[*byte])).collect();
        assert_eq!(pieces, "Привет 🙂");
        assert_eq!(text.finish(), "");
        assert_eq!(text.push(&[0xd0]), "");
        assert_eq!(text.finish(), "\u{fffd}");
        assert_eq!(text.push(&[b'a', 0xff, b'b']), "a\u{fffd}b");
    }

    #[test]
    fn a_token_is_its_bytes_a_control_token_is_nothing() {
        let vocab = HashMap::from([("Ġhi".to_owned(), 0), ("<|im_end|>".to_owned(), 1), ("<think>".to_owned(), 2)]);
        let vocabulary = Vocabulary::new(&vocab, &[1, CONTROL, USER_DEFINED]).unwrap();
        assert_eq!(vocabulary.bytes(0), b" hi");
        assert_eq!(vocabulary.bytes(1), b"");
        assert_eq!(vocabulary.bytes(2), b"<think>");
        assert_eq!(vocabulary.bytes(99), b"");
    }

    /// Basalt reading a prompt of text by itself, no pictures: the server
    /// builds no tokenizer, and still refuses what is not this model's.
    #[test]
    fn summary_and_type_lengths_are_checked_even_without_vision() {
        let load = |types: &str, summary: &str| {
            let files = Files {
                vocab: br#"{"a": 0, "<|im_end|>": 1}"#.to_vec(),
                types: types.as_bytes().to_vec(),
                merges: Vec::new(),
                summary: summary.as_bytes().to_vec(),
            };
            Model::new(&files, SamplingDefaults::default(), true, false)
        };
        assert!(load("[1, 3]", r#"{"pre": "qwen4"}"#).unwrap().tokenizer.is_none());
        for (types, summary, why) in [
            ("[1, 3]", r#"{"pre": "llama3"}"#, "llama3"),
            ("[1, 3]", r#"{"normalizer": "nfc"}"#, "nfc"),
            ("[1]", "{}", "token_type.json gives 1 types for the 2 tokens"),
            ("[1, 3]", "", "tokenizer.json does not read"),
        ] {
            let error = load(types, summary).err().expect(summary).to_string();
            assert!(error.contains(why), "{error}");
        }
    }
}
