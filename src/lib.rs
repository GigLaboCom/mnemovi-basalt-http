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
mod update;

use std::future::IntoFuture;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{ensure, Context, Result};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

pub use config::RunConfig;
pub use model::{Detokenizer, Files, Model, SamplingDefaults};
pub use update::{begin, command as update, run, Mode, Program, UpdateCommand};

/// How long the last connections have to close once the engine has ended: one
/// that stalls does not keep the server from ending, or from starting again.
const LEAVE: Duration = Duration::from_secs(10);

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
    /// What is done about a newer version. With `until_stdin_closes` nothing is:
    /// that is up to the program that started this one.
    pub update: Mode,
}

/// The log, on standard error; `RUST_LOG` sets it. The first call counts.
fn log() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_target(false)
        .with_writer(std::io::stderr)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        // Told on standard error too, which panics where nobody reads it: then
        // the server would not end with the program that started it.
        .log_internal_errors(false)
        .try_init();
}

/// Serve until SIGTERM, Ctrl+C or [`Options::until_stdin_closes`], or until a
/// newer version goes on in its place.
///
/// # Errors
/// An address that cannot be listened on, or an engine that does not start
/// with the server.
pub async fn serve(program: Program, config: RunConfig, model: Model, options: Options) -> Result<ExitCode> {
    let guard = access::Guard::new(options.api_key, options.access, options.allow)?;
    ensure!(
        options.bind.ip().is_loopback() || guard.closed(),
        "{} is reachable from outside this machine: set {} or --access",
        options.bind,
        program.variable("API_KEY")
    );
    // Bound before the engine loads: a port already taken is told at once,
    // and /health answers "loading" in the meantime.
    let listener = TcpListener::bind(options.bind).await.with_context(|| options.bind.to_string())?;
    let address = listener.local_addr()?;
    // Somebody stops it, or it ends by itself.
    let stopped = CancellationToken::new();
    let shutdown = stopped.child_token();
    let name = config.model_name.clone().unwrap_or_else(|| program.name.to_owned());
    let grammar = config.grammar();
    tracing::info!(tokens = model.vocabulary.len(), sampling = ?model.sampling, vision = model.vision, grammar, "the model is {name}");
    let (engine, handle) = engine::Engine::new(config, model.text, options.queue, shutdown.clone());
    let mode = if options.until_stdin_closes { Mode::Off } else { options.update };
    let updater = update::Updater::new(program, mode, handle.clone());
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
        update: updater.watch(),
    }));

    let signalled = stopped.clone();
    tokio::spawn(async move {
        signal().await;
        tracing::info!("stopping");
        signalled.cancel();
    });
    if options.until_stdin_closes || program.held() {
        let closed = stopped.clone();
        // A thread of its own: a read of standard input cannot be given up, and
        // the runtime would wait for it at the end.
        std::thread::spawn(move || {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            tracing::info!("stopping: standard input is closed");
            closed.cancel();
        });
    }
    // After an update the model is as it was before it.
    let load = program.restarted().unwrap_or(!options.unloaded);
    let gone = CancellationToken::new();
    let engine = tokio::spawn({
        let (shutdown, gone) = (shutdown.clone(), gone.clone());
        async move {
            let ended = engine.run(load).await;
            // Without an engine there is nothing to serve.
            shutdown.cancel();
            gone.cancel();
            ended
        }
    });
    let updater = tokio::spawn(updater.run(shutdown.clone()));
    tracing::info!("listening on http://{address}");
    let served = axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(shutdown.cancelled_owned());
    tokio::select! {
        served = served.into_future() => served?,
        () = async {
            gone.cancelled().await;
            tokio::time::sleep(LEAVE).await;
        } => {}
    }
    engine.await??;
    let installed = updater.await?;
    if let Some(ended) = update::end(program, installed, stopped.is_cancelled()).await {
        return Err(ended);
    }
    Ok(ExitCode::SUCCESS)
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
