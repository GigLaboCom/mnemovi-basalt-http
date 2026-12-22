//! basalt-http as version 99.0.0, for the tests to update to. `NEXT_FAILS` has
//! it not get as far as serving, each time in another way; orders by hand are
//! carried out all the same.

use std::process::ExitCode;

use basalt_http::Program;

#[path = "../../src/main.rs"]
#[allow(dead_code)]
mod program;

const NEXT: Program = Program { version: "99.0.0", ..program::PROGRAM };

/// The options of a version that knows none of today's.
#[derive(clap::Parser)]
struct Others {}

fn main() -> ExitCode {
    let by_hand = std::env::args().any(|arg| ["--version", "update"].contains(&arg.as_str()));
    let fails = std::env::var("NEXT_FAILS").ok().filter(|_| !by_hand).unwrap_or_default();
    if fails == "arguments" {
        return basalt_http::run(NEXT, async |_: Others| Ok(ExitCode::SUCCESS));
    }
    basalt_http::run(NEXT, async |arguments| {
        if !fails.is_empty() {
            basalt_http::begin(NEXT).await;
        }
        match fails.as_str() {
            "error" => anyhow::bail!("it does not start"),
            "panic" => panic!("it does not start"),
            "abort" => std::process::abort(),
            _ => program::start(NEXT, arguments).await,
        }
    })
}
