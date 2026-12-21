//! A Basalt model file (`.basalt`): the tokenizer's files, the chat protocol
//! and the sampling defaults in it.
//!
//! The layout is Basalt's (`tools/model_file.py`), little endian: a 64-byte
//! header (`BASALTMF`, version `u32`, sections `u32`, file bytes `u64`, this
//! part `u8`, further parts `u8`, 6 unused, the pack's id), then 128 bytes a
//! section (name 64, offset `u64`, bytes `u64`, sha256 32, part `u8`, 15
//! unused), all within the first 64 KiB. A section read is held to its sha256.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};

use crate::model::{Files, Model, SamplingDefaults};

const MAGIC: &[u8; 8] = b"BASALTMF";
const HEADER: usize = 64 << 10;
const HEAD: usize = 64;
const ENTRY: usize = 128;
/// The largest section read; the real ones are a few megabytes.
const SECTION_LIMIT: u64 = 256 << 20;

/// The model in `path`, read with its tokenizer if the engine is to read
/// pictures.
///
/// # Errors
/// Not a Basalt model file, a damaged one, or one whose chat is not written
/// here.
pub fn read(path: &Path, vision: bool) -> Result<Model> {
    let pack = Pack::open(path)?;
    let Meta { gguf_kv: facts } =
        serde_json::from_slice(&pack.read("meta")?).context("the meta section does not read")?;
    let protocol = facts.protocol.filter(|name| !name.is_empty()).or(facts.pre.filter(|pre| pre == "qwen4"));
    ensure!(
        protocol.as_deref() == Some("qwen4"),
        "the model's chat protocol is {protocol:?}, and only qwen4 is written here"
    );
    let files = Files {
        vocab: pack.read("tokenizer/vocab.json")?,
        types: pack.read("tokenizer/token_type.json")?,
        merges: pack.read("tokenizer/merges.txt")?,
        summary: pack.read("tokenizer/tokenizer.json")?,
    };
    let sampling = SamplingDefaults {
        temperature: facts.temperature.map(shortest),
        top_p: facts.top_p.map(shortest),
        top_k: facts.top_k,
        min_p: facts.min_p.map(shortest),
    };
    Model::new(&files, sampling, true, vision)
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

struct Section {
    part: u8,
    offset: u64,
    bytes: u64,
    sha256: [u8; 32],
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
                    Section {
                        part: entry[112],
                        offset: u64_at(entry, 64),
                        bytes: u64_at(entry, 72),
                        sha256: std::array::from_fn(|i| entry[80 + i]),
                    },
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
        let sha256: [u8; 32] = Sha256::digest(&bytes).into();
        ensure!(sha256 == section.sha256, "the {name} section's sha256 is not the header's: the model file is damaged");
        Ok(bytes)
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

    /// A model file of one part that holds `sections`, each with its sha256.
    fn model_file(sections: &[(&str, &[u8])]) -> Vec<u8> {
        let mut file = vec![0; HEADER];
        file[..8].copy_from_slice(MAGIC);
        file[8..12].copy_from_slice(&2u32.to_le_bytes());
        file[12..16].copy_from_slice(&u32::try_from(sections.len()).unwrap().to_le_bytes());
        for (at, (name, body)) in sections.iter().enumerate() {
            let entry = HEAD + at * ENTRY;
            let offset = file.len() as u64;
            file[entry..entry + name.len()].copy_from_slice(name.as_bytes());
            file[entry + 64..entry + 72].copy_from_slice(&offset.to_le_bytes());
            file[entry + 72..entry + 80].copy_from_slice(&(body.len() as u64).to_le_bytes());
            file[entry + 80..entry + 112].copy_from_slice(&Sha256::digest(body));
            file.extend_from_slice(body);
        }
        file
    }

    #[test]
    fn corrupted_section_bytes_fail_sha256_check() {
        let vocab = br#"{"a": 0}"#;
        let mut file = model_file(&[("tokenizer/vocab.json", vocab), ("meta", b"{}")]);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.basalt");
        std::fs::write(&path, &file).unwrap();
        assert_eq!(Pack::open(&path).unwrap().read("tokenizer/vocab.json").unwrap(), vocab);
        // A token spelled otherwise: still JSON, and another vocabulary.
        file[HEADER + 2] = b'b';
        std::fs::write(&path, &file).unwrap();
        let pack = Pack::open(&path).unwrap();
        let error = pack.read("tokenizer/vocab.json").unwrap_err().to_string();
        assert!(error.contains("the tokenizer/vocab.json section's sha256 is not the header's"), "{error}");
        assert_eq!(pack.read("meta").unwrap(), b"{}");
    }

    #[test]
    fn a_packed_float_reads_as_it_was_written() {
        assert_eq!(shortest(0.95_f32), 0.95);
        assert_eq!(shortest(1.0_f32), 1.0);
    }
}
