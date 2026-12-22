//! The server updates itself. Once a day it asks for the newest release
//! (`fetch.rs`), believes it by its signature (`release.rs`), unpacks it beside
//! the program, and in a quiet moment puts it in place and goes on as it, or as
//! the version before it if the new one does not get as far as serving
//! (`install.rs`).

mod fetch;
mod install;
mod release;

use std::io::Write;
use std::panic::AssertUnwindSafe;
use std::process::ExitCode;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use anyhow::{ensure, Context, Result};
use clap::Parser;
use futures_util::FutureExt;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{oneshot, watch};
use tokio::time::{sleep_until, Instant};
use tokio_util::sync::CancellationToken;

use self::fetch::Source;
use self::install::Staged;
use self::release::{Keys, Release, Version};
use crate::engine::{Handle, State};

pub use self::install::Place;

/// Set by a server for the one it starts in its place: whether the model was
/// `loaded` then.
const RESTARTED: &str = "RESTARTED";
/// Set where another process stands for the server; see `Place::stand`.
const HELD: &str = "HELD";

/// What a server is called, which its releases are too, and its version.
#[derive(Clone, Copy)]
pub struct Program {
    pub name: &'static str,
    pub version: &'static str,
}

impl Program {
    /// `BASALT_HTTP_…`
    pub(crate) fn variable(self, what: &str) -> String {
        format!("{}_{what}", self.name.to_uppercase().replace('-', "_"))
    }

    /// Whether the server was started by the one before it, and whether the
    /// model was loaded then.
    pub(crate) fn restarted(self) -> Option<bool> {
        std::env::var_os(self.variable(RESTARTED)).map(|state| state == "loaded")
    }

    /// Whether another process stands for it.
    pub(crate) fn held(self) -> bool {
        std::env::var_os(self.variable(HELD)).is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    /// Install a newer version in a quiet moment.
    Auto,
    /// Only say that there is one, in the log and in /v1/status.
    Notify,
    /// Ask nobody.
    Off,
}

struct Settings {
    source: Source,
    /// From the start to the first question.
    first: Duration,
    every: Duration,
    /// After a failure, and twice as long after each one more, up to `every`.
    retry: Duration,
    /// How long nobody may have asked for anything before a restart.
    quiet: Duration,
    /// A debug build is not replaced by a release.
    installs: bool,
}

impl Settings {
    fn of(program: Program) -> Settings {
        const MINUTE: Duration = Duration::from_secs(60);
        if let Some(test) = test(program) {
            let every = Duration::from_millis(test.every_ms);
            let keys = Keys::parse(&test.keys).expect("the test's keys");
            Settings {
                source: Source::new(program, Some(test.releases), keys),
                first: Duration::ZERO,
                every,
                retry: every,
                quiet: Duration::from_millis(test.quiet_ms),
                installs: true,
            }
        } else {
            Settings {
                source: Source::new(program, None, Keys::ours()),
                first: 5 * MINUTE,
                every: 24 * 60 * MINUTE,
                retry: 60 * MINUTE,
                quiet: 10 * MINUTE,
                installs: !cfg!(debug_assertions),
            }
        }
    }
}

/// What the tests set instead, in one variable that only a debug build reads.
#[derive(Deserialize)]
struct Test {
    releases: String,
    keys: String,
    every_ms: u64,
    quiet_ms: u64,
    /// Restart as on Windows, on any system.
    stands: bool,
}

fn test(program: Program) -> Option<Test> {
    if !cfg!(debug_assertions) {
        return None;
    }
    let text = std::env::var(program.variable("UPDATE_TEST")).ok()?;
    Some(serde_json::from_str(&text).expect("the test's settings"))
}

/// What a restart has to wait for, and what `/v1/status` says of an update.
pub struct Watch {
    engine: Handle,
    quiet: Duration,
    /// How many requests run or wait, and when the last one came or ended.
    asked: watch::Sender<(usize, Instant)>,
    newer: Mutex<Option<(Version, Stage)>>,
}

/// How far a newer version has got.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Fetching,
    /// It lies beside the program and waits for a quiet moment.
    Fetched,
    /// It is for somebody to install.
    Told,
}

/// A request that runs or waits, until it is dropped.
pub struct Asking(Arc<Watch>);

impl Drop for Asking {
    fn drop(&mut self) {
        self.0.asked.send_modify(|(count, last)| (*count, *last) = (*count - 1, Instant::now()));
    }
}

impl Watch {
    fn new(engine: Handle, quiet: Duration) -> Arc<Watch> {
        let asked = watch::Sender::new((0, Instant::now()));
        Arc::new(Watch { engine, quiet, asked, newer: Mutex::new(None) })
    }

    /// Of a request that the engine is for. One for `/health` or `/v1/status`
    /// is not: a program that watches the server would keep it from updating.
    pub fn ask(self: &Arc<Watch>) -> Asking {
        self.asked.send_modify(|(count, last)| (*count, *last) = (*count + 1, Instant::now()));
        Asking(self.clone())
    }

    /// The newer version and what it waits for.
    pub fn json(&self) -> Option<Value> {
        let (version, stage) = (*self.newer())?;
        let waits_for = match stage {
            Stage::Fetching => Some("download"),
            Stage::Fetched => self.waits_for(),
            Stage::Told => Some("install"),
        };
        Some(json!({"version": version.to_string(), "waits_for": waits_for}))
    }

    fn newer(&self) -> MutexGuard<'_, Option<(Version, Stage)>> {
        self.newer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Why this is no moment for a restart. `None`: it is one.
    fn waits_for(&self) -> Option<&'static str> {
        let (count, last) = *self.asked.borrow();
        if count > 0 {
            Some("requests")
        } else if matches!(*self.engine.state.borrow(), State::Loading | State::Unloading) {
            Some("engine")
        } else if self.engine.reserve.borrow().is_some() {
            Some("vram")
        } else if last.elapsed() < self.quiet {
            Some("quiet")
        } else {
            None
        }
    }

    /// Back in a moment for a restart.
    async fn quiet(&self) {
        let (mut asked, mut state, mut reserve) =
            (self.asked.subscribe(), self.engine.state.clone(), self.engine.reserve.clone());
        loop {
            // Before the look at it: what changes after that wakes this again.
            let last = asked.borrow_and_update().1;
            let Some(why) = self.waits_for() else { return };
            tokio::select! {
                Ok(()) = asked.changed() => {}
                Ok(()) = state.changed() => {}
                Ok(()) = reserve.changed() => {}
                () = sleep_until(last + self.quiet), if why == "quiet" => {}
            }
        }
    }
}

pub struct Updater {
    program: Program,
    settings: Settings,
    mode: Mode,
    place: Option<Place>,
    watch: Arc<Watch>,
}

impl Updater {
    pub fn new(program: Program, mode: Mode, engine: Handle) -> Updater {
        let settings = Settings::of(program);
        let watch = Watch::new(engine, settings.quiet);
        Updater { program, settings, mode, place: Place::here(program).ok(), watch }
    }

    pub fn watch(&self) -> Arc<Watch> {
        self.watch.clone()
    }

    /// Until `shutdown`, which it gives itself once a newer version is in place:
    /// then it comes back with where, and with whether the model is loaded.
    pub async fn run(mut self, shutdown: CancellationToken) -> Option<(Place, bool)> {
        tokio::select! {
            () = shutdown.cancelled() => None,
            installed = self.work() => {
                shutdown.cancel();
                Some(installed)
            }
        }
    }

    /// Back when a newer version is in place.
    async fn work(&mut self) -> (Place, bool) {
        let mut state = self.watch.engine.state.clone();
        if state.wait_for(|state| *state != State::Loading).await.is_err() {
            return std::future::pending().await; // The engine did not start.
        }
        // It serves, as far as the version before it did.
        if let Some(place) = &self.place {
            place.served();
        }
        if self.mode == Mode::Off {
            return std::future::pending().await;
        }
        let installs = self.mode == Mode::Auto && self.may_install();
        let mut staged: Option<Staged> = None;
        let mut next = Instant::now() + spread(self.settings.first);
        let mut pause = self.settings.retry;
        let mut failing = false;
        loop {
            let done = tokio::select! {
                () = sleep_until(next) => self.look(installs, &mut staged).await,
                () = self.watch.quiet(), if staged.is_some() => match self.install(&mut staged).await {
                    Ok(Some(installed)) => return installed,
                    Ok(None) => continue,
                    Err(error) => Err(error.context("the newer version is not installed")),
                },
            };
            match done {
                Ok(()) => {
                    (failing, pause) = (false, self.settings.retry);
                    next = Instant::now() + spread(self.settings.every);
                }
                Err(error) => {
                    // Once, not at every try.
                    if !std::mem::replace(&mut failing, true) {
                        tracing::warn!("no update, it is tried again: {error:#}");
                    }
                    next = Instant::now() + spread(pause);
                    pause = (pause * 2).min(self.settings.every);
                }
            }
        }
    }

    fn may_install(&self) -> bool {
        let why = match &self.place {
            _ if !self.settings.installs => "this is a debug build".to_owned(),
            None => "the program's own file is not found".to_owned(),
            Some(place) => {
                place.sweep();
                match place.aside() {
                    Ok(_) => return true,
                    Err(error) => format!("its folder cannot be written: {error}"),
                }
            }
        };
        tracing::warn!("a newer version is only told of, not installed: {why}");
        false
    }

    /// Ask for the newest release, and fetch it if it is to be installed. What
    /// is `staged` stays only while it is the one that is offered.
    async fn look(&self, installs: bool, staged: &mut Option<Staged>) -> Result<()> {
        let found = newer(self.program, &self.settings.source).await?;
        let refused = self.place.as_ref().and_then(Place::refused);
        let Some(release) = found.filter(|release| Some(release.version) != refused) else {
            *staged = None;
            *self.watch.newer() = None;
            return Ok(());
        };
        let version = release.version;
        if staged.as_ref().is_some_and(|staged| staged.version == version) {
            return Ok(());
        }
        *staged = None;
        let stage = if installs { Stage::Fetching } else { Stage::Told };
        let known = self.watch.newer().replace((version, stage));
        if known.map(|(version, _)| version) != Some(version) {
            let then = if installs { "is installed in a quiet moment" } else { "is there to be installed" };
            tracing::info!("{} {version} is out and {then}; this is {}", self.program.name, self.program.version);
        }
        if let (true, Some(place)) = (installs, &self.place) {
            *staged = Some(fetched(self.program, place, &self.settings.source, release).await?);
            *self.watch.newer() = Some((version, Stage::Fetched));
        }
        Ok(())
    }

    /// `None`: the moment has passed.
    async fn install(&self, staged: &mut Option<Staged>) -> Result<Option<(Place, bool)>> {
        let (Some(new), Some(place)) = (staged.as_ref(), &self.place) else { return Ok(None) };
        let there = place.is(new.version).await;
        // From here on nothing is waited for, so nobody comes in between.
        if self.watch.waits_for().is_some() {
            return Ok(None);
        }
        let loaded = matches!(*self.watch.engine.state.borrow(), State::Ready { .. });
        let installed = place.install(new, there, Some(loaded));
        let version = new.version;
        *staged = None;
        installed?;
        tracing::info!("{version} is in place of {}, and the server starts again as it", self.program.version);
        Ok(Some((place.clone(), loaded)))
    }
}

/// The newest release, if it is newer than this program.
async fn newer(program: Program, source: &Source) -> Result<Option<Release>> {
    let source = source.clone();
    let found = apart(move || source.newest()).await?;
    let version: Version = program.version.parse()?;
    Ok(found.filter(|release| release.version > version))
}

/// `release` beside the program, checked.
async fn fetched(program: Program, place: &Place, source: &Source, release: Release) -> Result<Staged> {
    let (place, source) = (place.clone(), source.clone());
    let staged = apart(move || place.stage(&source, &release)).await?;
    staged.check(program.name).await?;
    Ok(staged)
}

/// On a thread of its own: a download cannot be given up, and the runtime would
/// wait for it at the end.
async fn apart<T: Send + 'static>(work: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    let (done, result) = oneshot::channel();
    std::thread::spawn(move || drop(done.send(work())));
    result.await.context("the thread of the update has ended")?
}

/// Up to an eighth longer, so that not all servers ask at the same time.
fn spread(time: Duration) -> Duration {
    time + time.mul_f64(f64::from(getrandom::u32().unwrap_or(0)) / f64::from(u32::MAX) / 8.0)
}

/// `update`: look for a newer version, and install it.
#[derive(clap::Args)]
pub struct UpdateCommand {
    /// Only say whether there is one: then the exit code is 1.
    #[arg(long)]
    check: bool,
}

/// `update` by hand. The exit code: 0 for nothing newer or for one that is
/// installed, 1 for a newer one with `--check`, 2 for a refusal or a failure.
pub async fn command(program: Program, command: UpdateCommand) -> ExitCode {
    let (words, code) = match by_hand(program, command.check).await {
        Ok(done) => done,
        Err(error) => {
            eprintln!("Error: {error:?}");
            return ExitCode::from(2);
        }
    };
    println!("{words}");
    ExitCode::from(code)
}

async fn by_hand(program: Program, check: bool) -> Result<(String, u8)> {
    let Program { name, version } = program;
    let settings = Settings::of(program);
    let Some(release) = newer(program, &settings.source).await? else {
        return Ok((format!("{name} {version}: nothing newer is published"), 0));
    };
    let new = release.version;
    if check {
        return Ok((format!("{name} {new} is out; this is {version}"), 1));
    }
    ensure!(settings.installs, "{new} is out, but this is a debug build, which is not replaced");
    let place = Place::here(program)?;
    let staged = fetched(program, &place, &settings.source, release).await?;
    place.install(&staged, false, None)?;
    let previous = place.previous();
    let previous = previous.display();
    Ok((format!("{name} {new} is installed; {version} is kept as {previous}\nRestart the server if it runs"), 0))
}

/// The `main` of a server: `start` with its arguments. A version that was just
/// put in place and fails here, whatever the reason, gives way to the one
/// before it.
pub fn run<A: Parser>(program: Program, start: impl AsyncFnOnce(A) -> Result<ExitCode>) -> ExitCode {
    let runtime = tokio::runtime::Runtime::new().expect("a runtime");
    runtime.block_on(async {
        let mut command = A::command().version(program.version);
        let arguments = command.try_get_matches_from_mut(std::env::args_os());
        let arguments = arguments.and_then(|mut matches| A::from_arg_matches_mut(&mut matches));
        let failed = match arguments.map_err(|error| error.format(&mut command)) {
            Ok(arguments) => match AssertUnwindSafe(start(arguments)).catch_unwind().await {
                Ok(Ok(code)) => return code,
                Ok(Err(error)) => {
                    // Not `eprintln!`, which panics where nobody reads it.
                    let _ = writeln!(std::io::stderr(), "Error: {error:?}");
                    ExitCode::FAILURE
                }
                Err(_told_already) => ExitCode::from(101),
            },
            Err(error) => {
                let _ = error.print();
                ExitCode::from(u8::try_from(error.exit_code()).unwrap_or(2))
            }
        };
        if let (Some(_), Ok(place)) = (program.restarted(), Place::here(program)) {
            crate::log(); // It may have failed before there was one.
            place.give_way().await;
        }
        failed
    })
}

/// A server's end, stopped by somebody or not: with a newer version `installed`
/// that goes on in its place, and it comes back only with why that does not.
pub async fn end(program: Program, installed: Option<(Place, bool)>, stopped: bool) -> Option<anyhow::Error> {
    let Some((place, loaded)) = installed else {
        // Stopped before it served, say, which is no fault of its own.
        if let Ok(place) = Place::here(program) {
            place.served();
        }
        return None;
    };
    if stopped {
        // It would be on trial at a start by somebody else: another time.
        return place.undo(None).err();
    }
    Some(place.restart(loaded).await)
}

/// What a server does before anything that may fail.
pub async fn begin(program: Program) {
    crate::log();
    tracing::info!("{} {}", program.name, program.version);
    if let Ok(place) = Place::here(program) {
        place.begin().await;
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use futures_util::poll;

    use super::*;
    use crate::engine::Engine;

    const QUIET: Duration = Duration::from_secs(600);

    /// By the clock of the test, which runs only when nothing else does.
    #[tokio::test(start_paused = true)]
    async fn a_moment_is_quiet_when_nobody_has_asked_for_ten_minutes() {
        let config = serde_json::from_value(json!({"exe": "none"})).unwrap();
        let shutdown = CancellationToken::new();
        let (engine, handle) = Engine::new(config, true, 1, shutdown.clone());
        let watch = Watch::new(handle.clone(), QUIET);
        assert_eq!(watch.waits_for(), Some("engine"));
        let engine = tokio::spawn(engine.run(false));
        let mut state = handle.state.clone();
        state.wait_for(|state| *state != State::Loading).await.unwrap();
        assert_eq!(watch.waits_for(), Some("quiet"));

        let first = watch.ask();
        let second = watch.ask();
        let mut quiet = Box::pin(watch.quiet());
        assert!(poll!(&mut quiet).is_pending());
        tokio::time::sleep(2 * QUIET).await;
        drop(first);
        assert!(poll!(&mut quiet).is_pending());
        assert_eq!(watch.waits_for(), Some("requests"));
        drop(second);
        let ended = Instant::now();
        quiet.await;
        assert_eq!(ended.elapsed(), QUIET);

        // One that came and went begins it anew.
        drop(watch.ask());
        tokio::time::sleep(QUIET / 2).await;
        drop(watch.ask());
        let ended = Instant::now();
        watch.quiet().await;
        assert_eq!(ended.elapsed(), QUIET);

        handle.reserve(Some(1000)).await.unwrap();
        assert_eq!(watch.waits_for(), Some("vram"));
        let mut quiet = Box::pin(watch.quiet());
        assert!(poll!(&mut quiet).is_pending());
        handle.reserve(None).await.unwrap();
        quiet.await;
        shutdown.cancel();
        engine.await.unwrap().unwrap();
    }

    #[test]
    fn no_server_asks_sooner_than_the_others_by_more_than_an_eighth() {
        let day = Duration::from_secs(24 * 60 * 60);
        assert!((0..1000).map(|_| spread(day)).all(|time| time >= day && time <= day + day / 8));
        assert_eq!(spread(Duration::ZERO), Duration::ZERO);
    }

    #[test]
    fn only_github_is_asked_and_only_over_https() {
        let program = Program { name: "basalt-http", version: "0.0.1" };
        assert_eq!(program.variable("UPDATE"), "BASALT_HTTP_UPDATE");
        let may = |address: &str| Source::new(program, None, Keys::ours()).may_ask(&address.parse().unwrap());
        assert!(may("https://github.com/GigLaboCom/mnemovi-basalt-http/releases/latest/download/release.json"));
        assert!(may("https://release-assets.githubusercontent.com/x?y=z"));
        for address in [
            "http://github.com/x",
            "https://github.com.example.com/x",
            "https://example.com/github.com",
            "https://evilgithubusercontent.com/x",
            "https://github.com@example.com/x",
        ] {
            assert!(!may(address), "{address}");
        }
    }
}
