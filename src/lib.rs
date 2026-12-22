//! An OpenAI-compatible HTTP server over an engine that speaks Basalt's line
//! protocol: `basalt --serve`, and `strata --serve`, which Basalt grew from.
//! The program here is Basalt's; `strata-http` is the same server over the
//! other engine, with its own way to read a model.

pub mod access;
mod chat;
mod config;
mod engine;
mod machine;
mod model;
mod openai;
pub mod pack;
mod server;
mod stop;
mod tokenizer;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{ensure, Context, Result};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

pub use config::RunConfig;
pub use model::{Detokenizer, Files, Model, SamplingDefaults};

pub struct Options {
    /// Where to listen. Any address but loopback needs a key.
    pub bind: SocketAddr,
    pub api_key: Option<String>,
    /// Who may use it, read again when it changes; see [`access`].
    pub access: Option<PathBuf>,
    /// The addresses requests may come from, loopback aside.
    pub allow: Vec<access::Net>,
    /// How many requests may wait.
    pub queue: usize,
    /// How long one may wait.
    pub queue_wait: Duration,
    /// Start without the model.
    pub unloaded: bool,
    /// Stop when standard input closes: a program that starts this one and holds
    /// the other end is never outlived by it, however it ends.
    pub until_stdin_closes: bool,
}

/// The log, on standard error; `RUST_LOG` sets it.
pub fn log() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_target(false)
        .with_writer(std::io::stderr)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        // Told on standard error too, which panics where nobody reads it: then
        // the server would not end with the program that started it.
        .log_internal_errors(false)
        .init();
}

/// Serve until SIGTERM, Ctrl+C or [`Options::until_stdin_closes`]. `program` is what the server goes by.
///
/// # Errors
/// An address that cannot be listened on, or an engine that does not start
/// with the server.
pub async fn serve(program: &'static str, config: RunConfig, model: Model, options: Options) -> Result<()> {
    let guard = access::Guard::new(options.api_key, options.access, options.allow)?;
    ensure!(
        options.bind.ip().is_loopback() || guard.closed(),
        "{} is reachable from outside this machine: set {}_API_KEY or --access",
        options.bind,
        program.to_uppercase().replace('-', "_")
    );
    // Bound before the engine loads: a port already taken is told at once,
    // and /health answers "loading" in the meantime.
    let listener = TcpListener::bind(options.bind).await.with_context(|| options.bind.to_string())?;
    let address = listener.local_addr()?;
    let shutdown = CancellationToken::new();
    let name = config.model_name.clone().unwrap_or_else(|| program.to_owned());
    let grammar = config.grammar();
    tracing::info!(tokens = model.vocabulary.len(), sampling = ?model.sampling, vision = model.vision, grammar, "the model is {name}");
    let (engine, handle) = engine::Engine::new(config, model.text, options.queue, shutdown.clone());
    let router = server::router(Arc::new(server::Server {
        program,
        engine: handle,
        model,
        grammar,
        name,
        guard,
        queue_wait: options.queue_wait,
        requests: AtomicU64::new(0),
        machine: tokio::task::spawn_blocking(machine::Machine::here).await?,
    }));

    let signalled = shutdown.clone();
    tokio::spawn(async move {
        signal().await;
        tracing::info!("stopping");
        signalled.cancel();
    });
    if options.until_stdin_closes {
        let closed = shutdown.clone();
        // A thread of its own: a read of standard input cannot be given up, and
        // the runtime would wait for it at the end.
        std::thread::spawn(move || {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            tracing::info!("stopping: standard input is closed");
            closed.cancel();
        });
    }
    let engine = tokio::spawn({
        let shutdown = shutdown.clone();
        async move {
            let ended = engine.run(!options.unloaded).await;
            // Without an engine there is nothing to serve.
            shutdown.cancel();
            ended
        }
    });
    tracing::info!("listening on http://{address}");
    axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(shutdown.cancelled_owned())
        .await?;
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
