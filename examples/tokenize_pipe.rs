//! The server's tokenizer from the command line: for holding it to the
//! engines' reference tokenizers (`scripts/corpus-check.py`), and for timing it.
//!
//! ```sh
//! cargo run --release --example tokenize_pipe -- <tokenizer folder or .basalt file>
//! cargo run --release --example tokenize_pipe -- <tokenizer folder or .basalt file> --bench
//! ```
//!
//! Without `--bench`: a JSON string a line in, its ids a line out (a JSON
//! array), the text taken as data, as a message's own words are: no marker is
//! read in it. Each answer is checked first to come back to the same text
//! token by token, through the bytes of each token and the [`Detokenizer`] the
//! server streams an answer with; one that does not ends the program.
//!
//! With `--bench`: the time one piece of 10 KiB, 100 KiB and 1 MiB with no white
//! space takes, of three kinds; it fails where 1 MiB takes 25 times as long as
//! 100 KiB or longer, that is where the time grows with the square of the length.

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use basalt_http::{Detokenizer, Files, Model, SamplingDefaults};

/// 1 MiB against 100 KiB: ten times the text, so about ten times the time.
const LIMIT: f64 = 25.0;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, bench) = match args.as_slice() {
        [path] => (path, false),
        [path, flag] if flag == "--bench" => (path, true),
        _ => bail!("usage: tokenize_pipe <tokenizer folder or .basalt file> [--bench]"),
    };
    let model = load(Path::new(path))?;
    let tokenizer = model.tokenizer.as_ref().context("the model was read without its tokenizer")?;
    let encode = |text: &str| tokenizer.data(text);
    if bench {
        self::bench(encode)
    } else {
        pipe(&model, encode)
    }
}

/// A Strata pack's `tokenizer/` folder, or a Basalt model file.
fn load(path: &Path) -> Result<Model> {
    if !path.is_dir() {
        return basalt_http::pack::read(path, true);
    }
    let file = |name: &str| {
        let path = path.join(name);
        std::fs::read(&path).with_context(|| path.display().to_string())
    };
    let files = Files {
        vocab: file("vocab.json")?,
        types: file("token_type.json")?,
        merges: file("merges.txt")?,
        summary: file("tokenizer.json")?,
    };
    Model::new(&files, SamplingDefaults::default(), false, false)
}

fn pipe(model: &Model, encode: impl Fn(&str) -> Vec<u32>) -> Result<()> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for (at, line) in std::io::stdin().lock().lines().enumerate() {
        let text: String =
            serde_json::from_str(&line?).with_context(|| format!("line {} is not a JSON string", at + 1))?;
        let ids = encode(&text);
        let mut detokenizer = Detokenizer::default();
        let mut back: String = ids.iter().map(|id| detokenizer.push(model.vocabulary.bytes(*id))).collect();
        back.push_str(detokenizer.finish());
        ensure!(back == text, "line {}: the ids come back as {back:?}, not {text:?}", at + 1);
        serde_json::to_writer(&mut out, &ids)?;
        out.write_all(b"\n")?;
        // The caller reads an answer before it writes the next line.
        out.flush()?;
    }
    Ok(())
}

fn bench(encode: impl Fn(&str) -> Vec<u32>) -> Result<()> {
    let mut slow = Vec::new();
    for (kind, character) in [("ASCII letters", 'a'), ("CJK", '漢'), ("punctuation", '!')] {
        let mut times = Vec::new();
        for kib in [10, 100, 1024] {
            let text: String = std::iter::repeat_n(character, (kib << 10) / character.len_utf8()).collect();
            // The fastest of three: what the code takes, less what the machine was doing besides.
            let mut fastest = Duration::MAX;
            let mut count = 0;
            for _ in 0..3 {
                let start = Instant::now();
                count = encode(&text).len();
                fastest = fastest.min(start.elapsed());
            }
            println!("{kind:>13}  {kib:>5} KiB  {count:>7} ids  {:>9.2} ms", fastest.as_secs_f64() * 1e3);
            times.push(fastest);
        }
        let ratio = times[2].as_secs_f64() / times[1].as_secs_f64().max(f64::EPSILON);
        println!("{kind:>13}  1 MiB / 100 KiB: {ratio:.1}");
        if ratio >= LIMIT {
            slow.push(format!("{kind}: {ratio:.1}"));
        }
    }
    ensure!(slow.is_empty(), "1 MiB took {LIMIT} times as long as 100 KiB or longer: {}", slow.join(", "));
    Ok(())
}
