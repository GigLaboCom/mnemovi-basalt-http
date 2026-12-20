//! An OpenAI-compatible HTTP server over `basalt --serve`.
//!
//! ```text
//! basalt-http --config basalt.run.json [--bind 127.0.0.1:8089]
//! ```

mod chat;
mod config;
mod engine;
mod model;
mod openai;
mod server;
mod stop;
mod tokenizer;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{ensure, Context, Result};
use clap::Parser;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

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
}

#[tokio::main]
async fn main() -> Result<()> {
    let arguments = Arguments::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "basalt_http=info".into()),
        )
        .with_writer(std::io::stderr)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .init();
    ensure!(
        arguments.bind.ip().is_loopback() || arguments.api_key.is_some(),
        "{} is reachable from outside this machine: set BASALT_HTTP_API_KEY",
        arguments.bind
    );

    let config = config::RunConfig::load(&arguments.config)?;
    let path = config.model_file()?;
    let vision = config.vision();
    let model = tokio::task::spawn_blocking(move || model::read(&path, vision)).await??;
    ensure!(
        model.protocol.as_deref() == Some("qwen4"),
        "the model's chat protocol is {:?}, and only qwen4 is written here",
        model.protocol
    );
    tracing::info!(tokens = model.vocabulary.len(), sampling = ?model.sampling, vision, "the model file is read");

    // Bound before the engine loads: a port already taken is told at once,
    // and /health answers "loading" in the meantime.
    let listener = TcpListener::bind(arguments.bind).await.with_context(|| arguments.bind.to_string())?;
    let address = listener.local_addr()?;
    let shutdown = CancellationToken::new();
    let name = config.model_name.clone().unwrap_or_else(|| "basalt".to_owned());
    let grammar = config.grammar();
    let (engine, handle) = engine::Engine::new(config, usize::from(arguments.queue), shutdown.clone());
    let router = server::router(Arc::new(server::Server {
        engine: handle,
        vocabulary: model.vocabulary,
        can: openai::Abilities { sampling: model.sampling, grammar, tokenizer: model.tokenizer },
        model: name,
        api_key: arguments.api_key,
        queue_wait: Duration::from_secs(arguments.queue_wait),
        requests: AtomicU64::new(0),
    }));

    let signalled = shutdown.clone();
    tokio::spawn(async move {
        signal().await;
        tracing::info!("stopping");
        signalled.cancel();
    });
    let engine = tokio::spawn({
        let shutdown = shutdown.clone();
        async move {
            let ended = engine.run(!arguments.unloaded).await;
            // Without an engine there is nothing to serve.
            shutdown.cancel();
            ended
        }
    });
    tracing::info!("listening on http://{address}");
    axum::serve(listener, router).with_graceful_shutdown(shutdown.cancelled_owned()).await?;
    engine.await?
}

/// SIGTERM or Ctrl+C, whichever comes.
async fn signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut terminate) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = terminate.recv() => {}
                _ = tokio::signal::ctrl_c() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}
