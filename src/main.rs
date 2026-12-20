//! An OpenAI-compatible HTTP server over `basalt --serve`.
//!
//! ```text
//! basalt-http --config basalt.run.json [--bind 127.0.0.1:8089]
//! ```

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use basalt_http::{pack, serve, Options, RunConfig};
use clap::Parser;

#[derive(Parser)]
#[command(version, about)]
struct Arguments {
    /// The engine's run configuration: exe, args, cwd, env, model_name.
    #[arg(long, env = "BASALT_HTTP_CONFIG")]
    config: PathBuf,
    /// Where to listen. Any address but loopback needs an API key.
    #[arg(long, env = "BASALT_HTTP_BIND", default_value = "127.0.0.1:8089")]
    bind: SocketAddr,
    /// What a client sends as `Authorization: Bearer …`. From the environment
    /// only: a command line is read by every user of the machine.
    #[arg(skip = std::env::var("BASALT_HTTP_API_KEY").ok().filter(|key| !key.is_empty()))]
    api_key: Option<String>,
    /// How many requests may wait; one more is answered 503.
    #[arg(long, env = "BASALT_HTTP_QUEUE", default_value_t = 16, value_parser = clap::value_parser!(u16).range(1..))]
    queue: u16,
    /// How many seconds a request may wait for the ones before it, then 503.
    #[arg(long, env = "BASALT_HTTP_QUEUE_WAIT", default_value_t = 120)]
    queue_wait: u64,
    /// Start without the model. `POST /v1/load` loads it, or the first request.
    #[arg(long, env = "BASALT_HTTP_UNLOADED")]
    unloaded: bool,
    /// Stop when standard input closes, for a program that starts this one.
    #[arg(long)]
    until_stdin_closes: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let arguments = Arguments::parse();
    basalt_http::log();
    let config = RunConfig::load(&arguments.config)?;
    let model = pack::read(&config.model_file()?, config.vision())?;
    let options = Options {
        bind: arguments.bind,
        api_key: arguments.api_key,
        queue: arguments.queue.into(),
        queue_wait: Duration::from_secs(arguments.queue_wait),
        unloaded: arguments.unloaded,
        until_stdin_closes: arguments.until_stdin_closes,
    };
    serve("basalt-http", config, model, options).await
}
