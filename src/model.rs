//! What the server needs of a Basalt model file (`.basalt`): the bytes each
//! token stands for, the chat protocol, the model's own sampling defaults, and
//! its tokenizer where a prompt is sent as ids.
//!
//! The layout is Basalt's (`tools/model_file.py`), little endian: a 64-byte
//! header (`BASALTMF`, version `u32`, sections `u32`, file bytes `u64`, this
//! part `u8`, further parts `u8`, 6 unused, the pack's id), then 128 bytes a
//! section (name 64, offset `u64`, bytes `u64`, sha256 32, part `u8`, 15
//! unused), all within the first 64 KiB.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};

use crate::tokenizer::Tokenizer;

const MAGIC: &[u8; 8] = b"BASALTMF";
const HEADER: usize = 64 << 10;
const HEAD: usize = 64;
const ENTRY: usize = 128;
/// The largest section read; the real ones are a few megabytes.
const SECTION_LIMIT: u64 = 256 << 20;

/// GGUF token types: a control token is never text, a user-defined one is its
/// own spelling.
pub const CONTROL: u64 = 3;
pub const USER_DEFINED: u64 = 4;

pub struct Model {
    pub vocabulary: Vocabulary,
    /// Where a prompt may hold a picture: the engine takes one as ids.
    pub tokenizer: Option<Tokenizer>,
    /// `qwen4`, or what else the pack says its chat is written in.
    pub protocol: Option<String>,
    pub sampling: SamplingDefaults,
}

/// The pack's `general.sampling.*`, which a request's own fields override.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub min_p: Option<f64>,
}

pub fn read(path: &Path, tokenizer: bool) -> Result<Model> {
    let pack = Pack::open(path)?;
    let vocab: HashMap<String, u32> = pack.json("tokenizer/vocab.json")?;
    let types: Vec<u64> = pack.json("tokenizer/token_type.json")?;
    let meta: Meta = pack.json("meta")?;
    let facts = meta.gguf_kv;
    let vocabulary = Vocabulary::new(&vocab, &types)?;
    let tokenizer = if tokenizer {
        let merges = String::from_utf8(pack.read("tokenizer/merges.txt")?).context("the merges are not UTF-8")?;
        Some(Tokenizer::new(vocab, &types, &merges, &pack.json("tokenizer/tokenizer.json")?)?)
    } else {
        None
    };
    Ok(Model {
        vocabulary,
        tokenizer,
        protocol: facts.protocol.filter(|name| !name.is_empty()).or(facts.pre.filter(|pre| pre == "qwen4")),
        sampling: SamplingDefaults {
            temperature: facts.temperature.map(shortest),
            top_p: facts.top_p.map(shortest),
            top_k: facts.top_k,
            min_p: facts.min_p.map(shortest),
        },
    })
}

/// A GGUF `float32` as the shortest decimal that names it (0.949999988 → 0.95).
fn shortest(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

#[derive(serde::Deserialize)]
struct Meta {
    #[serde(default)]
    gguf_kv: Facts,
}

#[derive(Default, serde::Deserialize)]
struct Facts {
    #[serde(default, rename = "tokenizer.chat_protocol")]
    protocol: Option<String>,
    #[serde(default, rename = "tokenizer.ggml.pre")]
    pre: Option<String>,
    #[serde(default, rename = "general.sampling.temp")]
    temperature: Option<f32>,
    #[serde(default, rename = "general.sampling.top_p")]
    top_p: Option<f32>,
    #[serde(default, rename = "general.sampling.top_k")]
    top_k: Option<u32>,
    #[serde(default, rename = "general.sampling.min_p")]
    min_p: Option<f32>,
}

/// Every token's bytes, end to end, with where each one ends.
pub struct Vocabulary {
    bytes: Vec<u8>,
    ends: Vec<usize>,
}

impl Vocabulary {
    fn new(vocab: &HashMap<String, u32>, types: &[u64]) -> Result<Vocabulary> {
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

struct Section {
    part: u8,
    offset: u64,
    bytes: u64,
}

struct Pack {
    path: PathBuf,
    id: [u8; 32],
    sections: HashMap<String, Section>,
}

impl Pack {
    fn open(path: &Path) -> Result<Pack> {
        let (_, head) = open_part(path)?;
        ensure!(head[24] == 0, "{} is not the first part of its model", path.display());
        let count = u32_at(&head, 12) as usize;
        let sections = head[HEAD..]
            .chunks_exact(ENTRY)
            .take(count)
            .map(|entry| {
                let name = entry[..64].split(|byte| *byte == 0).next().unwrap_or_default();
                (
                    String::from_utf8_lossy(name).into_owned(),
                    Section { part: entry[112], offset: u64_at(entry, 64), bytes: u64_at(entry, 72) },
                )
            })
            .collect();
        Ok(Pack { path: path.to_owned(), id: pack_id(&head), sections })
    }

    fn read(&self, name: &str) -> Result<Vec<u8>> {
        let section = self.sections.get(name).with_context(|| format!("the model file has no {name} section"))?;
        let path = part_path(&self.path, section.part)?;
        let (mut file, head) = open_part(&path)?;
        ensure!(
            head[24] == section.part && pack_id(&head) == self.id,
            "{} is not a part of this model",
            path.display()
        );
        let size = file.metadata()?.len();
        let inside = section.offset.checked_add(section.bytes).is_some_and(|end| end <= size);
        ensure!(inside && section.bytes <= SECTION_LIMIT, "the {name} section lies outside its file or is too large");
        let mut bytes = vec![0; section.bytes as usize];
        file.seek(SeekFrom::Start(section.offset))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn json<T: serde::de::DeserializeOwned>(&self, name: &str) -> Result<T> {
        serde_json::from_slice(&self.read(name)?).with_context(|| format!("the {name} section does not read"))
    }
}

fn open_part(path: &Path) -> Result<(File, Vec<u8>)> {
    let mut file = File::open(path).with_context(|| path.display().to_string())?;
    let mut head = Vec::with_capacity(HEADER);
    file.by_ref().take(HEADER as u64).read_to_end(&mut head)?;
    ensure!(head.len() == HEADER && head.starts_with(MAGIC), "{} is not a Basalt model file", path.display());
    let version = u32_at(&head, 8);
    ensure!(matches!(version, 2 | 3), "{}: model file version {version} is not one this build reads", path.display());
    Ok((file, head))
}

/// Part `part` (from 0) of the model whose first file is `first`: its `-01`
/// becomes `-02`, `-03`, …
fn part_path(first: &Path, part: u8) -> Result<PathBuf> {
    if part == 0 {
        return Ok(first.to_owned());
    }
    let name = first.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    let Some(stem) = name.strip_suffix("-01.basalt") else {
        bail!("{name} does not name the first part of a model in parts");
    };
    Ok(first.with_file_name(format!("{stem}-{:02}.basalt", u32::from(part) + 1)))
}

fn pack_id(head: &[u8]) -> [u8; 32] {
    let mut id = [0; 32];
    id.copy_from_slice(&head[32..HEAD]);
    id
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|i| bytes[at + i]))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|i| bytes[at + i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::Prompt;

    /// Every prompt of `qwen4.json` as Basalt's own reference tokenizer reads
    /// it (`scripts/token-fixtures.py`). Needs the model's file, no card.
    #[test]
    #[ignore = "needs Qwen4-35B-A3B's .basalt file: BASALT_HTTP_TEST_MODEL=<file>"]
    fn a_real_models_prompts_are_the_ids_basalt_makes_of_them() {
        let path = std::env::var_os("BASALT_HTTP_TEST_MODEL").expect("BASALT_HTTP_TEST_MODEL");
        let tokenizer = read(Path::new(&path), true).unwrap().tokenizer.unwrap();
        let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!("../tests/fixtures/qwen4.json")).unwrap();
        let ids: Vec<Vec<u32>> = serde_json::from_str(include_str!("../tests/fixtures/tokens.json")).unwrap();
        assert_eq!(cases.len(), ids.len());
        for (case, ids) in cases.into_iter().zip(ids) {
            let text = case["text"].as_str().unwrap().to_owned();
            let plain = serde_json::from_value(case["plain"].clone()).unwrap();
            let cuts = serde_json::from_value(case["cuts"].clone()).unwrap();
            let prompt = Prompt { text, plain, cuts };
            assert_eq!(tokenizer.encode(&prompt), ids, "{}", prompt.text);
        }
    }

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

    #[test]
    fn a_packed_float_reads_as_it_was_written() {
        assert_eq!(shortest(0.95_f32), 0.95);
        assert_eq!(shortest(1.0_f32), 1.0);
    }
}
