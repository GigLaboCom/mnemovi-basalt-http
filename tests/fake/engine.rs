//! A stand-in for `basalt --serve`: the line protocol and nothing else. It
//! answers with the last user message, one byte a token, and what it does
//! otherwise is chosen by that message. A picture is as many rows as it has
//! bytes after its first eight, and an answer about pictures ends with the
//! rows' file. Every line it is sent goes to the file `FAKE_LOG` names.
//! With `--version` it is a server's newer version, `FAKE_VERSION`, that runs
//! and says so and does nothing else.

use std::io::{BufRead, Read, Write};
use std::sync::mpsc;

fn main() {
    if std::env::args().any(|arg| arg == "--version") {
        println!("basalt-http {}", std::env::var("FAKE_VERSION").expect("FAKE_VERSION"));
        return;
    }
    let mut log = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(std::env::var_os("FAKE_LOG").expect("FAKE_LOG"))
        .expect("the log opens");
    writeln!(log, "START").unwrap();
    // While this file is there: one start, which takes it away.
    let once = std::env::var_os("FAKE_BROKEN_ONCE").is_some_and(|once| std::fs::remove_file(once).is_ok());
    if once || std::env::var_os("FAKE_BROKEN").is_some() {
        eprintln!("the fake engine does not start");
        std::process::exit(3);
    }
    // While this file is there, the engine is loading.
    if let Some(gate) = std::env::var_os("FAKE_LOADING") {
        while std::path::Path::new(&gate).exists() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    println!("INFO eos_ids=257");
    println!("INFO text_prompt=1");
    println!("READY 4096 stop");

    let (sender, lines) = mpsc::channel();
    std::thread::spawn(move || {
        let mut input = std::io::stdin().lock();
        let mut line = String::new();
        while input.read_line(&mut line).unwrap_or(0) > 0 {
            let head = line.trim_end().to_owned();
            writeln!(log, "{head}").unwrap();
            let mut text = String::new();
            if head.starts_with("GENT ") {
                let bytes = head.split(' ').skip(2).find_map(|word| word.parse::<usize>().ok()).expect("a size");
                let mut payload = vec![0; bytes];
                input.read_exact(&mut payload).expect("the payload");
                text = String::from_utf8(payload).expect("UTF-8");
            }
            if sender.send((head, text)).is_err() {
                return;
            }
            line.clear();
        }
    });

    while let Ok((head, text)) = lines.recv() {
        if head == "QUIT" {
            return;
        }
        let words: Vec<&str> = head.split(' ').collect();
        match words[0] {
            "VRAM" => {
                match words.get(1) {
                    Some(&"4500") => println!("ERR VRAM: 1025 MiB of RAM needed, 472 free (nothing changed)"),
                    mib => println!("VRAM reserve_mib={} vram_free_mib=2200", mib.unwrap_or(&"544")),
                }
                continue;
            }
            "ENC" => {
                let picture = std::fs::read(words[1]).expect("the picture");
                if picture.ends_with(b"broken") {
                    println!("ENC ERR cannot read the image");
                } else {
                    let rows = picture.len() - 8;
                    std::fs::write(words[2], format!("{rows},")).expect("the rows");
                    println!("ENC OK {rows} 1 {rows} 1.0");
                }
                continue;
            }
            "GENT" | "GENI" => {}
            _ => continue,
        }
        let (text, rows) = match words.as_slice() {
            ["GENI", .., file, ids] => (spelled(ids), std::fs::read_to_string(file).expect("the rows")),
            _ => (text, String::new()),
        };
        let cap: usize = head.split(' ').nth(1).and_then(|n| n.parse().ok()).expect("a cap");
        let asked = text.rsplit("<|im_start|>user\n").next().unwrap_or_default();
        let asked = asked.split("<|im_end|>").next().unwrap_or_default();
        let prompt = text.len();
        match asked {
            "too long" => {
                println!("ERR context_no_room prompt={prompt} context=4096: the prompt leaves no room");
                continue;
            }
            "bad schema" => {
                println!("ERR grammar: no such type");
                continue;
            }
            "die" => {
                println!("PT {prompt} {cap}");
                println!("T 104");
                std::process::exit(9);
            }
            _ => {}
        }
        println!("PT {prompt} {cap}");
        println!("PP {prompt} {prompt} 1.0");
        let mut tokens: Vec<usize> = asked.bytes().chain(rows.bytes()).map(usize::from).collect();
        let mut finish = "stop";
        if tokens.len() >= cap {
            tokens.truncate(cap);
            finish = "length";
        } else {
            tokens.push(257);
        }
        // "forever": the same token until STOP comes.
        let forever = asked.starts_with("forever");
        let mut generated = 0;
        loop {
            if matches!(lines.try_recv(), Ok((line, _)) if line == "STOP") {
                finish = "cancel";
                break;
            }
            if forever {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let Some(token) = tokens.get(generated).copied().or(forever.then_some(120)) else {
                break;
            };
            println!("T {}", if forever && token == 257 { 120 } else { token });
            generated += 1;
        }
        println!("DONE {generated} {prompt} 1.5 2.5 {finish} 0 0 3 0 0");
    }
}

/// The ids of the tests' own model file back as text: a byte each, then the markers.
fn spelled(ids: &str) -> String {
    const MARKERS: [&str; 7] =
        ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];
    let mut bytes = Vec::new();
    for id in ids.split(',').map(|id| id.parse::<usize>().expect("an id")) {
        match u8::try_from(id) {
            Ok(byte) => bytes.push(byte),
            Err(_) => bytes.extend_from_slice(MARKERS[id - 256].as_bytes()),
        }
    }
    String::from_utf8(bytes).expect("UTF-8")
}
