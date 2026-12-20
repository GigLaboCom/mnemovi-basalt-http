//! An OpenAI-compatible HTTP server over `basalt --serve`.
//!
//! ```text
//! basalt-http --config basalt.run.json [--bind 127.0.0.1:8089]
//! basalt-http access add anna --file access.json
//! ```

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use basalt_http::access::{self, AccessCommand, Net};
use basalt_http::{pack, serve, Options, RunConfig};
use clap::Parser;

#[derive(Parser)]
#[command(version, about, subcommand_negates_reqs = true)]
struct Arguments {
    #[command(subcommand)]
    command: Option<Command>,
    /// The engine's run configuration: exe, args, cwd, env, model_name.
    #[arg(long, env = "BASALT_HTTP_CONFIG", required = true)]
    config: Option<PathBuf>,
    /// Where to listen. Any address but loopback needs an API key.
    #[arg(long, env = "BASALT_HTTP_BIND", default_value = "127.0.0.1:8089")]
    bind: SocketAddr,
    /// What a client sends as `Authorization: Bearer …`. From the environment
    /// only: a command line is read by every user of the machine.
    #[arg(skip = std::env::var("BASALT_HTTP_API_KEY").ok().filter(|key| !key.is_empty()))]
    api_key: Option<String>,
    /// Who may use it: people and the hashes of their tokens, made with
    /// `access add`. Read again when it changes.
    #[arg(long, env = "BASALT_HTTP_ACCESS")]
    access: Option<PathBuf>,
    /// The only addresses requests are taken from, as 10.0.0.7 or
    /// 192.168.1.0/24 or fd00::/8, comma-separated. Loopback always is.
    #[arg(long, env = "BASALT_HTTP_ALLOW", value_delimiter = ',')]
    allow: Vec<Net>,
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

#[derive(clap::Subcommand)]
enum Command {
    /// Who may use the server: a token for each person, in the file of --access.
    #[command(subcommand)]
    Access(AccessCommand),
}

#[tokio::main]
async fn main() -> Result<()> {
    let arguments = Arguments::parse();
    if let Some(Command::Access(command)) = arguments.command {
        return access::command(command, arguments.bind.port(), &mut std::io::stdout());
    }
    basalt_http::log();
    let config = RunConfig::load(&arguments.config.context("--config is needed")?)?;
    let model = pack::read(&config.model_file()?, config.vision())?;
    let options = Options {
        bind: arguments.bind,
        api_key: arguments.api_key,
        access: arguments.access,
        allow: arguments.allow,
        queue: arguments.queue.into(),
        queue_wait: Duration::from_secs(arguments.queue_wait),
        unloaded: arguments.unloaded,
        until_stdin_closes: arguments.until_stdin_closes,
    };
    serve("basalt-http", config, model, options).await
}
