//! The engine process and the one task that speaks to it.
//!
//! `basalt --serve` (and `strata --serve`) runs one request at a time over its standard input and
//! output, so one task owns the process and takes jobs from a bounded queue.
//! Strata's pictures are read by a second process, `strata-vision`, which the
//! same task owns: it starts before the engine, ends with it, and reads only
//! between two answers, never while the card is busy with one.
//! A job whose client has gone is skipped, or stopped with `STOP` when it is
//! the one running; an engine that dies is started again. Between two jobs the
//! task takes orders: to load the model, to unload it, to lend video memory.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use serde_json::{Map, Value};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::{sleep, timeout, Instant};
use tokio_util::sync::CancellationToken;

use crate::chat::Prompt;
use crate::config::{self, RunConfig};

/// An engine at work that prints nothing for this long is stuck (Basalt's own
/// server waits as long, for an answer and for a picture).
const SILENCE: Duration = Duration::from_secs(300);
/// An engine's time to end after `QUIT`.
const QUIT: Duration = Duration::from_secs(20);
const RESTART_FIRST: Duration = Duration::from_secs(1);
const RESTART_MOST: Duration = Duration::from_secs(60);
/// What the engine keeps free of the context behind prompt and answer.
const SLACK: u64 = 8;

#[derive(Debug, Clone, PartialEq)]
pub enum State {
    /// No engine runs and the card is free. `error`: why the last load failed.
    Unloaded {
        error: Option<String>,
    },
    Loading,
    Ready {
        context: u64,
        memory: Option<Memory>,
    },
    Unloading,
}

/// The engine's own figures after it gave video memory up or took it back.
pub type Memory = Map<String, Value>;

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Sampling {
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub min_p: Option<f64>,
    pub frequency_penalty: f64,
    pub presence_penalty: f64,
    pub seed: Option<i64>,
}

pub enum Input {
    /// Text the engine tokenizes by itself.
    Text(Prompt),
    /// Token ids, which is how a prompt with pictures is taken: `pads` is
    /// where in `ids` each picture's rows go.
    Ids { ids: Vec<u32>, pads: Vec<usize>, pictures: Vec<Vec<u8>> },
}

pub struct Request {
    pub input: Input,
    pub max_new: u64,
    pub sampling: Sampling,
    /// What the answer is held to (Basalt's `grammar` object).
    pub grammar: Option<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The engine has the prompt's size and takes the request.
    Accepted,
    Token(u32),
    Done(Done),
    Failed(Failure),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Done {
    pub generated: u64,
    pub prompt: u64,
    /// Prompt tokens the engine still held from an earlier request.
    pub reused: u64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: Finish,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
    Cancel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The prompt does not fit the context.
    TooLong(String),
    /// The request's own fault: a schema the grammar does not take, say.
    Refused(String),
    /// The engine's fault.
    Engine(String),
    /// Nobody's: the model was unloaded before the turn came.
    Unloaded,
}

pub struct Job {
    request: Request,
    events: mpsc::UnboundedSender<Event>,
    stop: CancellationToken,
}

/// A request in the engine's queue or at work. Dropped, it is taken back.
pub struct Running {
    pub events: mpsc::UnboundedReceiver<Event>,
    /// Cancelled, it ends the answer where it is; the `Done` still comes.
    pub stop: CancellationToken,
}

/// What an order comes back with: the memory's figures where the engine gave
/// any, or why it was not carried out.
pub type Answer = Result<Option<Memory>, Failure>;

enum Order {
    Load(oneshot::Sender<Answer>),
    Unload(oneshot::Sender<Answer>),
    /// Keep this many MiB of the card free; `None`: what the engine started with.
    Reserve(Option<u64>, oneshot::Sender<Answer>),
}

/// What the HTTP side holds.
#[derive(Clone)]
pub struct Handle {
    jobs: mpsc::Sender<Job>,
    orders: mpsc::UnboundedSender<Order>,
    pub state: watch::Receiver<State>,
    /// What was last asked to be kept free of the card.
    pub reserve: watch::Receiver<Option<u64>>,
}

impl Handle {
    /// Queue a request. `None`: the queue is full.
    pub fn submit(&self, request: Request) -> Option<Running> {
        let (events, receiver) = mpsc::unbounded_channel();
        let stop = CancellationToken::new();
        let job = Job { request, events, stop: stop.clone() };
        self.jobs.try_send(job).ok()?;
        Some(Running { events: receiver, stop })
    }

    /// Back when the model is loaded, or when it could not be.
    pub async fn load(&self) -> Answer {
        self.order(Order::Load).await
    }

    /// Back when the engine has ended, and the card with it is free. The
    /// request at work is finished first; those that wait are sent away.
    pub async fn unload(&self) -> Answer {
        self.order(Order::Unload).await
    }

    /// Back when the engine has made the room, between two requests. While no
    /// model is loaded the figure is kept for the next load.
    pub async fn reserve(&self, mib: Option<u64>) -> Answer {
        self.order(|reply| Order::Reserve(mib, reply)).await
    }

    async fn order(&self, order: impl FnOnce(oneshot::Sender<Answer>) -> Order) -> Answer {
        let (reply, answer) = oneshot::channel();
        let _ = self.orders.send(order(reply));
        answer.await.unwrap_or_else(|_| Err(Failure::Engine("the server is stopping".to_owned())))
    }
}

pub struct Engine {
    config: Arc<RunConfig>,
    /// Prompts come to it as text, so it must take them so.
    text: bool,
    jobs: mpsc::Receiver<Job>,
    orders: mpsc::UnboundedReceiver<Order>,
    state: watch::Sender<State>,
    shutdown: CancellationToken,
    /// What was last asked to be kept free: a load starts with it.
    reserve: watch::Sender<Option<u64>>,
    /// Who waits for the load under way.
    loads: Vec<oneshot::Sender<Answer>>,
}

/// Why an engine is started.
#[derive(Clone, Copy, PartialEq)]
enum Why {
    /// With the server. One that does not start is a configuration to mend.
    First,
    /// Somebody asked, by an order or by a request.
    Asked,
    /// The last one died.
    Again,
}

enum Start {
    Ready(Box<Process>, u64),
    Failed(anyhow::Error),
    Unload(oneshot::Sender<Answer>),
    Shutdown,
}

enum End {
    Shutdown,
    Unload(oneshot::Sender<Answer>),
    Died(anyhow::Error),
}

impl Engine {
    pub fn new(config: RunConfig, text: bool, queue: usize, shutdown: CancellationToken) -> (Engine, Handle) {
        let (jobs, job_receiver) = mpsc::channel(queue);
        let (orders, order_receiver) = mpsc::unbounded_channel();
        let (state, watched) = watch::channel(State::Loading);
        let (reserve, reserved) = watch::channel(None);
        let engine = Engine {
            config: Arc::new(config),
            text,
            jobs: job_receiver,
            orders: order_receiver,
            state,
            shutdown,
            reserve,
            loads: Vec::new(),
        };
        (engine, Handle { jobs, orders, state: watched, reserve: reserved })
    }

    /// Run the engine until `shutdown`, from the start if `load`. One that
    /// dies is started again, after a pause that doubles up to a minute.
    ///
    /// # Errors
    /// The engine the server starts with did not start.
    pub async fn run(mut self, load: bool) -> Result<()> {
        let mut wanted = load.then_some(Why::First);
        let mut error = None;
        let mut first = None;
        let mut pause = RESTART_FIRST;
        loop {
            let Some(why) = wanted else {
                self.state.send_replace(State::Unloaded { error: error.take() });
                tokio::select! {
                    biased;
                    () = self.shutdown.cancelled() => return Ok(()),
                    Some(order) = self.orders.recv() => match order {
                        Order::Load(reply) => {
                            self.loads.push(reply);
                            wanted = Some(Why::Asked);
                        }
                        Order::Unload(reply) => drop(reply.send(Ok(None))),
                        Order::Reserve(mib, reply) => self.keep(mib, reply),
                    },
                    Some(job) = self.jobs.recv() => if !job.events.is_closed() {
                        first = Some(job);
                        wanted = Some(Why::Asked);
                    },
                }
                continue;
            };
            self.state.send_replace(State::Loading);
            let delay = if why == Why::Again { pause } else { Duration::ZERO };
            let unload = match self.start(delay).await {
                Start::Shutdown => return Ok(()),
                Start::Unload(reply) => reply,
                Start::Failed(failed) => {
                    let failed = failed.context("the engine did not start");
                    if why == Why::First {
                        return Err(failed);
                    }
                    tracing::error!("{failed:#}");
                    if why == Why::Again {
                        pause = (pause * 2).min(RESTART_MOST);
                        continue;
                    }
                    let words = format!("{failed:#}");
                    self.state.send_replace(State::Unloaded { error: Some(words.clone()) });
                    self.turn_away(first.take(), &Failure::Engine(words.clone()));
                    error = Some(words);
                    wanted = None;
                    continue;
                }
                Start::Ready(mut process, context) => {
                    tracing::info!(context, "the engine is ready");
                    pause = RESTART_FIRST;
                    match self.serve(&mut process, context, first.take()).await {
                        End::Shutdown => {
                            process.quit().await;
                            return Ok(());
                        }
                        End::Unload(reply) => {
                            self.state.send_replace(State::Unloading);
                            process.quit().await;
                            reply
                        }
                        End::Died(error) => {
                            tracing::error!("the engine is started again: {error:#}");
                            self.state.send_replace(State::Loading);
                            // Its memory on the card is free once it is gone.
                            process.kill().await;
                            wanted = Some(Why::Again);
                            continue;
                        }
                    }
                }
            };
            tracing::info!("the engine is unloaded");
            // Those that waited must not load it again behind the order's back.
            self.turn_away(first.take(), &Failure::Unloaded);
            self.state.send_replace(State::Unloaded { error: None });
            let _ = unload.send(Ok(None));
            wanted = None;
        }
    }

    fn keep(&mut self, mib: Option<u64>, reply: oneshot::Sender<Answer>) {
        self.reserve.send_replace(mib);
        let _ = reply.send(Ok(None));
    }

    /// Everybody who waits for a load that is not to be.
    fn turn_away(&mut self, first: Option<Job>, why: &Failure) {
        for load in self.loads.drain(..) {
            let _ = load.send(Err(why.clone()));
        }
        for job in first.into_iter().chain(std::iter::from_fn(|| self.jobs.try_recv().ok())) {
            let _ = job.events.send(Event::Failed(why.clone()));
        }
    }

    /// A process up to its `READY`, heeding the orders that come meanwhile.
    async fn start(&mut self, delay: Duration) -> Start {
        let cancel = self.shutdown.child_token();
        let starting = Process::start(self.config.clone(), self.text, delay, cancel.clone());
        tokio::pin!(starting);
        let mut unload = None;
        let started = loop {
            tokio::select! {
                started = &mut starting => break started,
                Some(order) = self.orders.recv(), if unload.is_none() => match order {
                    Order::Load(reply) => self.loads.push(reply),
                    Order::Unload(reply) => {
                        cancel.cancel();
                        unload = Some(reply);
                    }
                    Order::Reserve(mib, reply) => self.keep(mib, reply),
                },
            }
        };
        match (unload, started) {
            (Some(reply), Ok(Some((process, _)))) => {
                process.quit().await;
                Start::Unload(reply)
            }
            (Some(reply), _) => Start::Unload(reply),
            (None, Ok(Some((process, context)))) => Start::Ready(Box::new(process), context),
            (None, Ok(None)) => Start::Shutdown,
            (None, Err(error)) => Start::Failed(error),
        }
    }

    /// Jobs, one after another, and between them the orders.
    async fn serve(&mut self, process: &mut Process, context: u64, mut first: Option<Job>) -> End {
        let mut memory = None;
        let reserve = *self.reserve.borrow();
        if reserve.is_some() {
            match process.lend(reserve).await {
                Ok(Ok(figures)) => memory = Some(figures),
                Ok(Err(refused)) => tracing::warn!("the engine keeps the memory it started with: {refused}"),
                Err(error) => return End::Died(error),
            }
        }
        self.state.send_replace(State::Ready { context, memory: memory.clone() });
        for load in self.loads.drain(..) {
            let _ = load.send(Ok(memory.clone()));
        }
        loop {
            let job = match first.take() {
                Some(job) => job,
                None => tokio::select! {
                    biased;
                    () = self.shutdown.cancelled() => return End::Shutdown,
                    line = process.line() => match line {
                        Ok(_) => continue,
                        Err(error) => return End::Died(error),
                    },
                    Some(order) = self.orders.recv() => match order {
                        Order::Load(reply) => {
                            let _ = reply.send(Ok(memory.clone()));
                            continue;
                        }
                        Order::Unload(reply) => return End::Unload(reply),
                        Order::Reserve(mib, reply) => match process.lend(mib).await {
                            Ok(Ok(figures)) => {
                                self.reserve.send_replace(mib);
                                memory = Some(figures);
                                self.state.send_replace(State::Ready { context, memory: memory.clone() });
                                let _ = reply.send(Ok(memory.clone()));
                                continue;
                            }
                            Ok(Err(refused)) => {
                                let _ = reply.send(Err(Failure::Refused(refused)));
                                continue;
                            }
                            Err(error) => {
                                self.state.send_replace(State::Loading);
                                let _ = reply.send(Err(Failure::Engine(format!("{error:#}"))));
                                return End::Died(error);
                            }
                        },
                    },
                    Some(job) = self.jobs.recv() => job,
                },
            };
            if job.events.is_closed() {
                continue;
            }
            if let Err(error) = process.answer(&job, context, &self.shutdown).await {
                // Before the client hears of it: what it sends next is told
                // to wait, not queued behind a load of a minute.
                self.state.send_replace(State::Loading);
                let _ = job.events.send(Event::Failed(Failure::Engine(format!("{error:#}"))));
                return End::Died(error);
            }
        }
    }
}

struct Process {
    child: Child,
    input: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    /// Strata's picture reader, where the configuration names one.
    reader: Option<Reader>,
    /// Where the engine runs: a path in a line to it may be named from here.
    workdir: Option<PathBuf>,
}

impl Process {
    /// `None`: cancelled, and the process gone.
    async fn start(
        config: Arc<RunConfig>,
        text: bool,
        delay: Duration,
        cancel: CancellationToken,
    ) -> Result<Option<(Process, u64)>> {
        tokio::select! {
            () = cancel.cancelled() => return Ok(None),
            () = sleep(delay) => {}
        }
        // The reader first, as Strata starts it: on the card, it takes its
        // memory before the engine fills the rest with experts.
        let reader = match &config.reader {
            Some(wanted) => {
                let mut reader = Reader::spawn(&config, wanted)?;
                let ready = tokio::select! {
                    () = cancel.cancelled() => None,
                    ready = timeout(wanted.ready_within(), reader.ready()) => Some(ready),
                };
                let Some(ready) = ready else {
                    reader.child.kill().await?;
                    return Ok(None);
                };
                ready.context("the picture reader was not ready in time")??;
                Some(reader)
            }
            None => None,
        };
        let mut process = Process::spawn(&config, reader)?;
        let ready = tokio::select! {
            () = cancel.cancelled() => None,
            ready = timeout(config.ready_within(), process.ready(text)) => Some(ready),
        };
        let Some(ready) = ready else {
            // Waited for: only then is its memory free.
            process.kill().await;
            return Ok(None);
        };
        let context = match ready.context("the engine was not ready in time") {
            Ok(Ok(context)) => context,
            Ok(Err(error)) | Err(error) => {
                process.kill().await;
                return Err(error);
            }
        };
        Ok(Some((process, context)))
    }

    fn spawn(config: &RunConfig, reader: Option<Reader>) -> Result<Process> {
        let mut command = Command::new(&config.exe);
        command
            .arg("--serve")
            .args(&config.args)
            .envs(&config.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true);
        if let Some(cwd) = &config.cwd {
            command.current_dir(cwd);
        }
        // As the engine's own relative paths are read: from the server's folder.
        let workdir = std::env::current_dir().ok().map(|here| match &config.cwd {
            Some(cwd) => here.join(cwd),
            None => here,
        });
        let mut child = command.spawn().with_context(|| config.exe.display().to_string())?;
        let input = child.stdin.take().context("no standard input")?;
        let output = child.stdout.take().context("no standard output")?;
        Ok(Process { child, input, lines: BufReader::new(output).lines(), reader, workdir })
    }

    /// The engine and its reader, gone and their memory free.
    async fn kill(&mut self) {
        let _ = self.child.kill().await;
        if let Some(reader) = &mut self.reader {
            let _ = reader.child.kill().await;
        }
    }

    async fn ready(&mut self, text: bool) -> Result<u64> {
        let mut takes_text = false;
        while let Some(line) = self.lines.next_line().await? {
            let mut words = line.split_ascii_whitespace();
            match words.next() {
                Some("INFO") => takes_text |= words.any(|word| word == "text_prompt=1"),
                Some("READY") => {
                    let context = words.next().and_then(|n| n.parse().ok()).context("READY names no context")?;
                    ensure!(
                        takes_text || !text,
                        "this engine does not take a prompt as text (Basalt 0.4.1 and later do)"
                    );
                    ensure!(words.any(|word| word == "stop"), "this engine cannot stop a running request");
                    return Ok(context);
                }
                _ => {}
            }
        }
        let status = self.child.wait().await?;
        bail!("it ended before it was ready ({status}); its own words are above")
    }

    async fn line(&mut self) -> Result<String> {
        self.lines.next_line().await?.context("the engine ended")
    }

    async fn send(&mut self, bytes: &[u8]) -> Result<()> {
        self.input.write_all(bytes).await?;
        Ok(self.input.flush().await?)
    }

    /// The line that answers a command: the first one `read` knows.
    async fn reply<T>(&mut self, command: &str, read: impl Fn(&str) -> Option<T>) -> Result<T> {
        self.send(format!("{command}\n").as_bytes()).await?;
        let reply = async {
            loop {
                if let Some(reply) = read(&self.line().await?) {
                    return Ok(reply);
                }
            }
        };
        timeout(SILENCE, reply).await.with_context(|| format!("the engine said nothing for {} s", SILENCE.as_secs()))?
    }

    /// Keep `mib` of the card free, or what the engine started with. The inner
    /// error is its refusal, after which it works on as before.
    async fn lend(&mut self, mib: Option<u64>) -> Result<Result<Memory, String>> {
        let command = mib.map_or_else(|| "VRAM".to_owned(), |mib| format!("VRAM {mib}"));
        self.reply(&command, |line| {
            if let Some(refused) = line.strip_prefix("ERR ") {
                return Some(Err(refused.trim_start_matches("VRAM: ").to_owned()));
            }
            let figures = line.strip_prefix("VRAM ")?.split_ascii_whitespace().filter_map(|word| word.split_once('='));
            let number = |value: &str| value.parse::<i64>().map_or_else(|_| Value::from(value), Value::from);
            Some(Ok(figures.map(|(key, value)| (key.to_owned(), number(value))).collect()))
        })
        .await
    }

    /// The pictures as the rows the model reads, in one file, and how many
    /// rows each one takes. The inner error is the picture's own fault.
    async fn encode(&mut self, pictures: &[Vec<u8>]) -> Result<Result<Encoded, String>> {
        let (dir, told) = rows_place(&std::env::temp_dir(), self.workdir.as_deref())?;
        let mut all = tokio::fs::File::create(dir.path().join("rows")).await?;
        let mut rows = Vec::with_capacity(pictures.len());
        // One at a time: each `ENC` then has exactly one line for an answer.
        for bytes in pictures {
            let read = match &mut self.reader {
                Some(reader) => reader.read(bytes).await?,
                None => self.read(bytes, dir.path()).await?,
            };
            match read {
                Ok((count, part)) => {
                    rows.push(count);
                    all.write_all(&tokio::fs::read(&part).await?).await?;
                }
                Err(why) => return Ok(Err(why)),
            }
        }
        all.flush().await?;
        Ok(Ok(Encoded { _dir: dir, told, rows }))
    }

    /// A picture read by the engine itself, as Basalt's reads it: how many rows
    /// it is, and the file of them in `dir`.
    async fn read(&mut self, bytes: &[u8], dir: &Path) -> Result<Result<(usize, PathBuf), String>> {
        let (picture, part) = (dir.join("picture"), dir.join("part"));
        tokio::fs::write(&picture, bytes).await?;
        let command = format!("ENC {} {}", quoted(&picture)?, quoted(&part)?);
        let rows = self
            .reply(&command, |line| {
                let words = line.strip_prefix("ENC ")?;
                let rows = words.strip_prefix("OK ").and_then(|words| words.split(' ').next()?.parse().ok());
                Some(rows.ok_or_else(|| words.trim_start_matches("ERR").trim().to_owned()))
            })
            .await?;
        Ok(rows.map(|rows| (rows, part)))
    }

    /// One request, to its `DONE` or `ERR`. `Err`: the process is of no more
    /// use, and the request has not been told.
    async fn answer(&mut self, job: &Job, context: u64, shutdown: &CancellationToken) -> Result<()> {
        let request = &job.request;
        // The rows' file is there until the answer is.
        let mut encoded = None;
        let bytes = match &request.input {
            Input::Text(prompt) => text_payload(request, prompt),
            Input::Ids { ids, pads, pictures } => {
                if !pictures.is_empty() {
                    match self.encode(pictures).await? {
                        Ok(rows) => encoded = Some(rows),
                        Err(why) => {
                            let why = format!("a picture could not be read: {why}");
                            let _ = job.events.send(Event::Failed(Failure::Refused(why)));
                            return Ok(());
                        }
                    }
                    if job.events.is_closed() {
                        return Ok(());
                    }
                }
                let ids = expand(ids, pads, encoded.as_ref().map_or(&[], |encoded| &encoded.rows));
                let room = context.saturating_sub(SLACK + ids.len() as u64);
                if room == 0 {
                    let why = format!("the prompt is {} tokens and the context {context}", ids.len());
                    let _ = job.events.send(Event::Failed(Failure::TooLong(why)));
                    return Ok(());
                }
                ids_payload(request, &ids, room, encoded.as_ref().map(|encoded| encoded.told.as_str()))
            }
        };
        self.send(&bytes).await?;
        let mut stopping = false;
        let mut heard = Instant::now();
        loop {
            let line = tokio::select! {
                () = job.events.closed(), if !stopping => {
                    self.send(b"STOP\n").await?;
                    stopping = true;
                    continue;
                }
                () = job.stop.cancelled(), if !stopping => {
                    self.send(b"STOP\n").await?;
                    stopping = true;
                    continue;
                }
                () = shutdown.cancelled(), if !stopping => {
                    self.send(b"STOP\n").await?;
                    stopping = true;
                    let _ = job.events.send(Event::Failed(Failure::Engine("the server is stopping".to_owned())));
                    continue;
                }
                () = tokio::time::sleep_until(heard + SILENCE) => {
                    bail!("the engine said nothing for {} s", SILENCE.as_secs())
                }
                line = self.lines.next_line() => line?.context("the engine ended during the request")?,
            };
            heard = Instant::now();
            let Some(event) = event(&line) else { continue };
            let last = matches!(event, Event::Done(_) | Event::Failed(_));
            let _ = job.events.send(event);
            if last {
                return Ok(());
            }
        }
    }

    async fn quit(mut self) {
        let _ = self.send(b"QUIT\n").await;
        // Read on: an engine with a full pipe would never reach the QUIT.
        let drained = async {
            while let Ok(Some(_)) = self.lines.next_line().await {}
            self.child.wait().await
        };
        if timeout(QUIT, drained).await.is_err() {
            tracing::warn!("the engine did not end in time and is killed");
            let _ = self.child.kill().await;
        }
        if let Some(reader) = self.reader {
            reader.quit().await;
        }
    }
}

/// `strata-vision`: `READY <width> …` once it has loaded, then for every
/// `ENC <picture> <rows>` an `OK <rows> <columns> <lines> <ms>` or `ERR …`,
/// until `QUIT`. It splits a line at its spaces and knows no quotes, so it
/// runs in a folder of its own and is given the names in it.
struct Reader {
    child: Child,
    input: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    dir: TempDir,
}

impl Reader {
    fn spawn(config: &RunConfig, reader: &config::Reader) -> Result<Reader> {
        let dir = private_dir().context("no folder for the picture reader")?;
        let exe = config.absolute(&reader.exe)?;
        let mut command = Command::new(&exe);
        command
            .args(reader.args(&config.absolute(&reader.mmproj)?))
            .envs(&reader.env)
            .current_dir(dir.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true);
        let mut child = command.spawn().with_context(|| exe.display().to_string())?;
        let input = child.stdin.take().context("no standard input")?;
        let output = child.stdout.take().context("no standard output")?;
        Ok(Reader { child, input, lines: BufReader::new(output).lines(), dir })
    }

    async fn ready(&mut self) -> Result<()> {
        while let Some(line) = self.lines.next_line().await? {
            if let Some(why) = line.strip_prefix("ERR") {
                bail!("the picture reader did not start: {}", why.trim());
            }
            if line.starts_with("READY") {
                return Ok(());
            }
        }
        let status = self.child.wait().await?;
        bail!("the picture reader ended before it was ready ({status}); its own words are above")
    }

    /// How many rows the picture is, and the file of them. The inner error is
    /// the picture's own fault.
    async fn read(&mut self, bytes: &[u8]) -> Result<Result<(usize, PathBuf), String>> {
        tokio::fs::write(self.dir.path().join("picture"), bytes).await?;
        self.input.write_all(b"ENC picture part\n").await?;
        self.input.flush().await?;
        let answer = async {
            loop {
                let line = self.lines.next_line().await?.context("the picture reader ended")?;
                if let Some(why) = line.strip_prefix("ERR") {
                    return anyhow::Ok(Err(why.trim().to_owned()));
                }
                if let Some(words) = line.strip_prefix("OK ") {
                    let rows = words.split(' ').next().and_then(|rows| rows.parse().ok());
                    return Ok(Ok(rows.context("the picture reader named no rows")?));
                }
            }
        };
        let rows: Result<usize, String> = timeout(SILENCE, answer)
            .await
            .with_context(|| format!("the picture reader said nothing for {} s", SILENCE.as_secs()))??;
        Ok(rows.map(|rows| (rows, self.dir.path().join("part"))))
    }

    async fn quit(mut self) {
        let _ = self.input.write_all(b"QUIT\n").await;
        let _ = self.input.flush().await;
        let drained = async {
            while let Ok(Some(_)) = self.lines.next_line().await {}
            self.child.wait().await
        };
        if timeout(QUIT, drained).await.is_err() {
            tracing::warn!("the picture reader did not end in time and is killed");
            let _ = self.child.kill().await;
        }
    }
}

struct Encoded {
    _dir: TempDir,
    /// The rows' file as `GENI` names it.
    told: String,
    rows: Vec<usize>,
}

/// A folder nobody else on the machine reads: pictures go through it.
fn private_dir() -> std::io::Result<TempDir> {
    private_dir_in(&std::env::temp_dir())
}

fn private_dir_in(parent: &Path) -> std::io::Result<TempDir> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("basalt-http-");
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
    builder.tempdir_in(parent)
}

/// The folder for a request's pictures, and how `GENI` names the rows' file
/// in it. The engines split that line at its spaces and take no quotes: Strata
/// ends the path at the first space, Basalt (0.8 and later) at the last. So
/// where the temporary folder has a space in its path (a Windows user called
/// "John Smith"), the folder is made in the engine's working directory instead
/// and named from there, which has none.
fn rows_place(temp: &Path, workdir: Option<&Path>) -> Result<(TempDir, String)> {
    let dir = private_dir_in(temp).context("no folder for the pictures")?;
    let path = utf8(&dir.path().join("rows"))?;
    if !path.contains(char::is_whitespace) {
        return Ok((dir, path));
    }
    let near = workdir.map(|workdir| {
        let near = private_dir_in(workdir)?;
        let name = near.path().strip_prefix(workdir).map_err(std::io::Error::other)?.join("rows");
        Ok::<_, std::io::Error>((near, name))
    });
    match near {
        Some(Ok((near, name))) => {
            let name = utf8(&name)?;
            if !name.contains(char::is_whitespace) {
                return Ok((near, name));
            }
        }
        Some(Err(error)) => tracing::warn!("no folder for the pictures in the engine's working directory: {error}"),
        None => {}
    }
    tracing::warn!(
        "the pictures go through \"{path}\", a path with a space in it: Basalt 0.8 and later read it whole, \
         Strata does not"
    );
    Ok((dir, path))
}

/// A path as one line takes it.
fn utf8(path: &Path) -> Result<String> {
    let path = path.to_str().context("the folder for temporary files is not UTF-8")?;
    ensure!(!path.contains(['\n', '\r']), "the folder for temporary files has a line break in its name");
    Ok(path.to_owned())
}

/// A path as `ENC` takes it: in quotes when a space would end it.
fn quoted(path: &Path) -> Result<String> {
    let path = utf8(path)?;
    if path.contains([' ', '\t', '"']) {
        return Ok(format!("\"{}\"", path.replace('\\', "\\\\").replace('"', "\\\"")));
    }
    Ok(path.to_owned())
}

/// `ids` with the token at each of `pads` written once for every row of its picture.
pub(crate) fn expand(ids: &[u32], pads: &[usize], rows: &[usize]) -> Vec<u32> {
    let mut all = Vec::with_capacity(ids.len() + rows.iter().sum::<usize>());
    let mut from = 0;
    for (&pad, &rows) in pads.iter().zip(rows) {
        all.extend_from_slice(&ids[from..pad]);
        all.extend(std::iter::repeat_n(ids[pad], rows));
        from = pad + 1;
    }
    all.extend_from_slice(&ids[from..]);
    all
}

/// A line of a running request; `None` for what only its own server reads.
fn event(line: &str) -> Option<Event> {
    let mut words = line.split_ascii_whitespace();
    match words.next()? {
        // `PT` follows a prompt of text; one of ids is known to be taken by
        // the first word of its being read.
        "PT" | "PP" | "RESUME" => Some(Event::Accepted),
        "T" => words.next()?.parse().ok().map(Event::Token),
        "DONE" => {
            let words: Vec<&str> = words.collect();
            let count = |at: usize| words.get(at).and_then(|n| n.parse().ok()).unwrap_or(0);
            let ms = |at: usize| words.get(at).and_then(|n| n.parse().ok()).unwrap_or(0.0);
            let finish = match words.get(4).copied().unwrap_or_default() {
                "stop" => Finish::Stop,
                "length" | "room" => Finish::Length,
                "cancel" => Finish::Cancel,
                other => return Some(Event::Failed(Failure::Engine(format!("the engine ended the answer: {other}")))),
            };
            Some(Event::Done(Done {
                generated: count(0),
                prompt: count(1),
                reused: count(7),
                prompt_ms: ms(2),
                decode_ms: ms(3),
                finish,
            }))
        }
        "ERR" => Some(Event::Failed(failure(line.strip_prefix("ERR")?.trim()))),
        _ => None,
    }
}

fn failure(words: &str) -> Failure {
    const TOO_LONG: [&str; 3] = ["context_overflow ", "context_no_room ", "context_kv_room "];
    const REFUSED: [&str; 6] =
        ["prompt (", "bad request:", "sampling ", "grammar:", "logit_bias:", "a token id is outside"];
    if TOO_LONG.iter().any(|code| words.starts_with(code)) {
        Failure::TooLong(words.split_once(": ").map_or(words, |(_, message)| message).to_owned())
    } else if REFUSED.iter().any(|start| words.starts_with(start)) {
        Failure::Refused(words.to_owned())
    } else {
        Failure::Engine(words.to_owned())
    }
}

/// `GENT <max_new> clip=1[ key=value…] <bytes>[ plain=a:b,…][ cut=c,…]`, a
/// newline, then the prompt's bytes. `clip=1`: the cap gives way to the room
/// the context leaves.
fn text_payload(request: &Request, prompt: &Prompt) -> Vec<u8> {
    let mut line = format!("GENT {} clip=1{} {}", request.max_new, keys(request), prompt.text.len());
    if !prompt.plain.is_empty() {
        let spans: Vec<String> = prompt.plain.iter().map(|(a, b)| format!("{a}:{b}")).collect();
        line.push_str(&format!(" plain={}", spans.join(",")));
    }
    if !prompt.cuts.is_empty() {
        let cuts: Vec<String> = prompt.cuts.iter().map(usize::to_string).collect();
        line.push_str(&format!(" cut={}", cuts.join(",")));
    }
    line.push('\n');
    line.push_str(&prompt.text);
    line.into_bytes()
}

/// `GEN <max_new>[ key=value…] <id,id,…>`, or `GENI` with the file of the
/// pictures' rows before the ids, as `rows_place` names it. Neither has
/// `clip`: the cap is cut here.
fn ids_payload(request: &Request, ids: &[u32], room: u64, rows: Option<&str>) -> Vec<u8> {
    let mut line = format!("GEN {}{}", request.max_new.min(room), keys(request));
    if let Some(rows) = rows {
        line.insert(3, 'I');
        line.push(' ');
        line.push_str(rows);
    }
    let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
    line.push_str(&format!(" {}\n", ids.join(",")));
    line.into_bytes()
}

/// The sampling and the grammar, each key with a space before it.
fn keys(request: &Request) -> String {
    let Request { sampling, grammar, .. } = request;
    let mut line = String::new();
    if sampling.temperature > 0.0 {
        line.push_str(&format!(" temperature={}", sampling.temperature));
        if let Some(top_p) = sampling.top_p {
            line.push_str(&format!(" top_p={top_p}"));
        }
        if let Some(top_k) = sampling.top_k {
            line.push_str(&format!(" top_k={top_k}"));
        }
        if let Some(min_p) = sampling.min_p {
            line.push_str(&format!(" min_p={min_p}"));
        }
    }
    let (frequency, presence) = (sampling.frequency_penalty, sampling.presence_penalty);
    if frequency != 0.0 {
        line.push_str(&format!(" penalty_freq={frequency}"));
    }
    if presence != 0.0 {
        line.push_str(&format!(" penalty_present={presence}"));
    }
    if frequency != 0.0 || presence != 0.0 {
        // The window llama.cpp and Basalt's server count penalties over.
        line.push_str(" penalty_last_n=64");
    }
    if let Some(seed) = sampling.seed {
        // The engine reads 0 as "from the clock", so every seed goes one up.
        line.push_str(&format!(" seed={}", (seed as u64).wrapping_add(1).max(1)));
    }
    if let Some(grammar) = grammar {
        line.push_str(" grammar=");
        line.push_str(&one_word(grammar));
    }
    line
}

/// JSON as one ASCII word: the engine splits the line at spaces, and in
/// compact JSON a space or a non-ASCII character is only ever inside a string.
fn one_word(value: &Value) -> String {
    let mut word = String::new();
    for c in value.to_string().chars() {
        if c.is_ascii_graphic() {
            word.push(c);
        } else {
            for unit in c.encode_utf16(&mut [0; 2]) {
                word.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    word
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn request(sampling: Sampling, grammar: Option<Value>) -> String {
        let prompt = Prompt { text: "<a>б".to_owned(), plain: vec![(3, 5)], cuts: vec![3] };
        let request = Request { input: Input::Text(Prompt::default()), max_new: 7, sampling, grammar };
        String::from_utf8(text_payload(&request, &prompt)).unwrap()
    }

    #[test]
    fn a_prompt_of_ids_is_cut_to_the_room_and_names_its_pictures() {
        let request = |max_new| Request {
            input: Input::Text(Prompt::default()),
            max_new,
            sampling: Sampling { seed: Some(4), ..Sampling::default() },
            grammar: None,
        };
        let line = |max_new, rows| String::from_utf8(ids_payload(&request(max_new), &[1, 2], 50, rows)).unwrap();
        assert_eq!(line(7, None), "GEN 7 seed=5 1,2\n");
        assert_eq!(line(70, Some("/tmp/rows")), "GENI 50 seed=5 /tmp/rows 1,2\n");
        assert_eq!(line(70, Some("basalt-http-x/rows")), "GENI 50 seed=5 basalt-http-x/rows 1,2\n");
    }

    /// A Windows user called "John Smith": the engines would cut the path.
    #[test]
    fn a_rows_path_with_a_space_is_named_from_the_engines_folder() {
        let base = tempfile::tempdir().unwrap();
        let (plain, spaced, work) =
            (base.path().join("plain"), base.path().join("John Smith"), base.path().join("w x"));
        for dir in [&plain, &spaced, &work] {
            std::fs::create_dir(dir).unwrap();
        }

        let (dir, told) = rows_place(&plain, Some(&work)).unwrap();
        assert_eq!(Path::new(&told), dir.path().join("rows"));
        assert!(dir.path().starts_with(&plain));

        let (dir, told) = rows_place(&spaced, Some(&work)).unwrap();
        assert!(Path::new(&told).is_relative() && !told.contains(' ') && told.ends_with("rows"), "{told}");
        assert!(dir.path().starts_with(&work) && dir.path().is_dir());
        assert_eq!(work.join(&told), dir.path().join("rows"));
        let gone = dir.path().to_owned();
        drop(dir);
        assert!(!gone.exists());

        // No folder can be made there: the path as it is, which Basalt reads.
        for workdir in [Some(base.path().join("missing")), None] {
            let (dir, told) = rows_place(&spaced, workdir.as_deref()).unwrap();
            assert_eq!(Path::new(&told), dir.path().join("rows"));
            assert!(told.contains("John Smith"));
        }
    }

    #[test]
    fn a_picture_takes_the_place_of_its_pad() {
        assert_eq!(expand(&[1, 9, 2, 9, 3], &[1, 3], &[2, 3]), [1, 9, 9, 2, 9, 9, 9, 3]);
        assert_eq!(expand(&[1, 2], &[], &[]), [1, 2]);
    }

    #[test]
    fn a_path_with_a_space_is_quoted() {
        assert_eq!(quoted(Path::new("/tmp/a/picture")).unwrap(), "/tmp/a/picture");
        assert_eq!(quoted(Path::new("C:\\My \"x\"")).unwrap(), r#""C:\\My \"x\"""#);
        assert!(quoted(Path::new("a\nQUIT")).is_err());
    }

    #[test]
    fn a_greedy_request_names_no_sampling() {
        let sampling = Sampling { top_p: Some(0.95), top_k: Some(20), ..Sampling::default() };
        assert_eq!(request(sampling, None), "GENT 7 clip=1 5 plain=3:5 cut=3\n<a>б");
    }

    #[test]
    fn every_field_reaches_the_line_and_a_seed_is_never_the_clocks() {
        let sampling = Sampling {
            temperature: 0.2,
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: Some(0.05),
            frequency_penalty: 0.5,
            presence_penalty: -0.5,
            seed: Some(0),
        };
        assert_eq!(
            request(sampling, None),
            "GENT 7 clip=1 temperature=0.2 top_p=0.95 top_k=20 min_p=0.05 penalty_freq=0.5 penalty_present=-0.5 \
             penalty_last_n=64 seed=1 5 plain=3:5 cut=3\n<a>б"
        );
        let last = Sampling { seed: Some(-1), ..Sampling::default() };
        assert!(request(last, None).contains(" seed=1 "));
    }

    #[test]
    fn a_grammar_is_one_ascii_word_that_says_the_same() {
        let grammar = json!({"schema": {"title": "a b", "enum": ["да 🙂", "tab\t"]}});
        let line = request(Sampling::default(), Some(grammar.clone()));
        let head = line.lines().next().unwrap();
        let word = head.split(' ').find_map(|word| word.strip_prefix("grammar=")).unwrap();
        assert!(word.is_ascii());
        assert_eq!(serde_json::from_str::<Value>(word).unwrap(), grammar);
    }

    #[test]
    fn the_engines_lines_are_read() {
        assert_eq!(event("T 42"), Some(Event::Token(42)));
        assert_eq!(event("PT 40 100"), Some(Event::Accepted));
        assert_eq!(event("PP 40 40 1 2"), Some(Event::Accepted));
        assert_eq!(event("CONV parked=0"), None);
        let Some(Event::Done(done)) = event("DONE 12 40 3.5 80.1 stop 4 6 32 0 0 0 0 0.0 8") else {
            panic!("not a DONE")
        };
        assert_eq!((done.generated, done.prompt, done.reused), (12, 40, 32));
        assert_eq!(done.finish, Finish::Stop);
        assert!(matches!(event("DONE 1 40 1 1 nonfinite"), Some(Event::Failed(Failure::Engine(_)))));
    }

    #[test]
    fn an_error_is_the_requests_or_the_engines() {
        assert_eq!(
            failure("context_no_room prompt=9 context=8: the prompt is too long"),
            Failure::TooLong("the prompt is too long".to_owned())
        );
        assert!(matches!(failure("grammar: no such type"), Failure::Refused(_)));
        assert!(matches!(failure("out of RAM"), Failure::Engine(_)));
    }

    /// A shell script in the engine's place, and the engine task over it.
    #[cfg(unix)]
    struct Scripted {
        script: PathBuf,
        shutdown: CancellationToken,
        engine: tokio::task::JoinHandle<Result<()>>,
        handle: Handle,
    }

    #[cfg(unix)]
    impl Scripted {
        async fn ready(name: &str, words: &str) -> Scripted {
            use std::os::unix::fs::PermissionsExt;
            let script = std::env::temp_dir().join(format!("basalt-http-{name}-{}.sh", std::process::id()));
            std::fs::write(&script, format!("#!/bin/sh\necho INFO text_prompt=1\necho READY 100 stop\n{words}"))
                .unwrap();
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
            let config = serde_json::from_value(json!({"exe": script})).unwrap();
            let shutdown = CancellationToken::new();
            let (engine, mut handle) = Engine::new(config, true, 4, shutdown.clone());
            let engine = tokio::spawn(engine.run(true));
            handle.state.wait_for(|state| *state != State::Loading).await.unwrap();
            Scripted { script, shutdown, engine, handle }
        }

        fn submit(&self) -> Running {
            let prompt = Prompt { text: "x\n".to_owned(), ..Prompt::default() };
            let request =
                Request { input: Input::Text(prompt), max_new: 1, sampling: Sampling::default(), grammar: None };
            self.handle.submit(request).unwrap()
        }

        async fn end(self) {
            self.shutdown.cancel();
            self.engine.await.unwrap().unwrap();
            std::fs::remove_file(&self.script).unwrap();
        }
    }

    /// An engine and Strata's picture reader as shell scripts in `dir`: the
    /// engine keeps a copy of every rows' file it is named, the reader makes
    /// one of `rows-of-<picture>;` and refuses a picture that says `broken`.
    #[cfg(unix)]
    fn with_reader(dir: &Path, reader_starts: &str) -> RunConfig {
        use std::os::unix::fs::PermissionsExt;
        let script = |name: &str, body: String| {
            let path = dir.join(name);
            std::fs::write(&path, format!("#!/bin/sh\n{body}")).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
            path
        };
        let log = |name: &str| dir.join(name).display().to_string();
        let engine = script(
            "engine.sh",
            format!(
                "echo READY 100 stop\nwhile read line; do echo \"$line\" >> {engine}; case \"$line\" in \
                 GENI*) set -- $line; cat \"$3\" >> {rows}; echo PP 1 1 1 1; echo DONE 0 1 0 0 stop;; \
                 QUIT) exit 0;; esac; done\n",
                engine = log("engine.log"),
                rows = log("rows"),
            ),
        );
        let reader = script(
            "reader.sh",
            format!(
                "echo \"$@\" > {reader}\n{reader_starts}\nwhile read word picture part; do \
                 echo \"$word $picture $part\" >> {reader}; case \"$word\" in \
                 ENC) if [ \"$(cat \"$picture\")\" = broken ]; then echo ERR cannot read the image; \
                 else printf \"rows-of-%s;\" \"$(cat \"$picture\")\" > \"$part\"; echo OK 2 1 2 3; fi;; \
                 QUIT) exit 0;; esac; done\n",
                reader = log("reader.log"),
            ),
        );
        serde_json::from_value(json!({"exe": engine, "reader": {"exe": reader, "mmproj": dir.join("mmproj.gguf")}}))
            .unwrap()
    }

    #[cfg(unix)]
    fn picture(bytes: &[u8]) -> Request {
        let input = Input::Ids { ids: vec![5, 9, 6], pads: vec![1], pictures: vec![bytes.to_vec()] };
        Request { input, max_new: 1, sampling: Sampling::default(), grammar: None }
    }

    /// The reader starts before the engine, reads what the engine is then
    /// named in `GENI`, and ends with it.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_reader_beside_the_engine_reads_its_pictures_and_ends_with_it() {
        let dir = tempfile::tempdir().unwrap();
        let config = with_reader(dir.path(), "echo stray words; echo READY 2048 own");
        let shutdown = CancellationToken::new();
        let (engine, mut handle) = Engine::new(config, false, 4, shutdown.clone());
        let engine = tokio::spawn(engine.run(true));
        handle.state.wait_for(|state| *state != State::Loading).await.unwrap();
        let read = std::fs::read_to_string(dir.path().join("reader.log")).unwrap();
        let mmproj = dir.path().join("mmproj.gguf").display().to_string();
        assert_eq!(read, format!("--mmproj {mmproj} --max-tokens 300\n"));

        let mut running = handle.submit(picture(b"pic")).unwrap();
        assert!(matches!(running.events.recv().await, Some(Event::Accepted)));
        assert!(matches!(running.events.recv().await, Some(Event::Done(_))));
        let mut refused = handle.submit(picture(b"broken")).unwrap();
        assert_eq!(
            refused.events.recv().await,
            Some(Event::Failed(Failure::Refused("a picture could not be read: cannot read the image".to_owned())))
        );
        assert!(matches!(handle.unload().await, Ok(None)));

        let sent = std::fs::read_to_string(dir.path().join("engine.log")).unwrap();
        let geni = sent.lines().next().unwrap();
        assert!(geni.starts_with("GENI 1 /") && geni.ends_with(" 5,9,9,6"), "{geni}");
        assert_eq!(std::fs::read_to_string(dir.path().join("rows")).unwrap(), "rows-of-pic;");
        let read = std::fs::read_to_string(dir.path().join("reader.log")).unwrap();
        assert_eq!(read.lines().skip(1).collect::<Vec<_>>(), ["ENC picture part", "ENC picture part", "QUIT  "]);
        assert_eq!(sent.lines().last(), Some("QUIT"));
        shutdown.cancel();
        engine.await.unwrap().unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_reader_that_does_not_start_is_told_with_its_words() {
        let dir = tempfile::tempdir().unwrap();
        let config = with_reader(dir.path(), "echo ERR this GPU is not in the build; exit 1");
        let (engine, _handle) = Engine::new(config, false, 4, CancellationToken::new());
        let failed = engine.run(true).await.unwrap_err();
        assert!(format!("{failed:#}").contains("the picture reader did not start: this GPU is not in the build"));
        assert!(!dir.path().join("engine.log").exists());
    }

    /// An engine that stops talking but is slow to go: whoever hears of the
    /// failure already sees the engine loading.
    #[cfg(unix)]
    #[tokio::test]
    async fn the_engine_is_loading_before_its_failure_is_told() {
        let engine = Scripted::ready("slow-death", "read line\nexec sleep 600 >&-\n").await;
        let told = engine.submit().events.recv().await;
        assert!(matches!(told, Some(Event::Failed(Failure::Engine(_)))), "{told:?}");
        assert_eq!(*engine.handle.state.borrow(), State::Loading);
        engine.end().await;
    }

    /// The request at work comes to its end, those behind it are sent away:
    /// run, they would hold the card; kept, they would load the model again.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_unload_waits_for_the_request_at_work_and_for_no_other() {
        let words = "while read line; do case \"$line\" in GENT*) echo PT 1 1;; \
                     STOP) echo DONE 0 1 0 0 cancel;; QUIT) exit 0;; esac; done\n";
        let engine = Scripted::ready("unload", words).await;
        let mut running = engine.submit();
        assert_eq!(running.events.recv().await, Some(Event::Accepted));
        let mut waiting = engine.submit();
        let handle = engine.handle.clone();
        let mut unload = Box::pin(handle.unload());
        assert!(futures_util::poll!(&mut unload).is_pending());
        assert!(matches!(*engine.handle.state.borrow(), State::Ready { .. }));
        running.stop.cancel();
        assert!(matches!(running.events.recv().await, Some(Event::Done(_))));
        assert_eq!(waiting.events.recv().await, Some(Event::Failed(Failure::Unloaded)));
        assert!(matches!(unload.await, Ok(None)));
        assert_eq!(*engine.handle.state.borrow(), State::Unloaded { error: None });
        engine.end().await;
    }
}
