//! The engine process and the one task that speaks to it.
//!
//! `basalt --serve` runs one request at a time over its standard input and
//! output, so one task owns the process and takes jobs from a bounded queue.
//! A job whose client has gone is skipped, or stopped with `STOP` when it is
//! the one running; an engine that dies is started again.

use std::process::Stdio;
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, watch};
use tokio::time::{sleep, timeout, Instant};
use tokio_util::sync::CancellationToken;

use crate::chat::Prompt;
use crate::config::RunConfig;

/// A running request whose engine prints nothing for this long is stuck
/// (Basalt's own server waits as long).
const SILENCE: Duration = Duration::from_secs(300);
/// An engine's time to end after `QUIT`.
const QUIT: Duration = Duration::from_secs(20);
const RESTART_FIRST: Duration = Duration::from_secs(1);
const RESTART_MOST: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum State {
    Loading,
    Ready { context: u64 },
}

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

pub struct Request {
    pub prompt: Prompt,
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

/// What the HTTP side holds.
#[derive(Clone)]
pub struct Handle {
    jobs: mpsc::Sender<Job>,
    pub state: watch::Receiver<State>,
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
}

pub struct Engine {
    config: RunConfig,
    jobs: mpsc::Receiver<Job>,
    state: watch::Sender<State>,
    shutdown: CancellationToken,
}

impl Engine {
    pub fn new(config: RunConfig, queue: usize, shutdown: CancellationToken) -> (Engine, Handle) {
        let (jobs, receiver) = mpsc::channel(queue);
        let (state, watched) = watch::channel(State::Loading);
        let engine = Engine { config, jobs: receiver, state, shutdown };
        (engine, Handle { jobs, state: watched })
    }

    /// Run the engine until `shutdown`. An engine that never once gets ready
    /// is a configuration to mend, so it ends the program; one that dies later
    /// is started again, after a pause that doubles up to a minute.
    ///
    /// # Errors
    /// The engine did not start the first time.
    pub async fn run(mut self) -> Result<()> {
        let mut been_ready = false;
        let mut pause = RESTART_FIRST;
        loop {
            self.state.send_replace(State::Loading);
            let started = tokio::select! {
                () = self.shutdown.cancelled() => return Ok(()),
                started = Process::start(&self.config) => started,
            };
            match started {
                Ok((mut process, context)) => {
                    been_ready = true;
                    pause = RESTART_FIRST;
                    tracing::info!(context, "the engine is ready");
                    self.state.send_replace(State::Ready { context });
                    match self.serve(&mut process).await {
                        Ok(()) => {
                            process.quit().await;
                            return Ok(());
                        }
                        Err(error) => {
                            tracing::error!("the engine is started again: {error:#}");
                            // Its memory on the card is free once it is gone.
                            let _ = process.child.kill().await;
                        }
                    }
                }
                Err(error) if been_ready => tracing::error!("the engine did not start: {error:#}"),
                Err(error) => return Err(error.context("the engine did not start")),
            }
            self.state.send_replace(State::Loading);
            tokio::select! {
                () = self.shutdown.cancelled() => return Ok(()),
                () = sleep(pause) => {}
            }
            pause = (pause * 2).min(RESTART_MOST);
        }
    }

    /// Jobs, one after another. `Ok` when asked to shut down, `Err` when the
    /// process is no longer of use.
    async fn serve(&mut self, process: &mut Process) -> Result<()> {
        loop {
            tokio::select! {
                biased;
                () = self.shutdown.cancelled() => return Ok(()),
                line = process.lines.next_line() => {
                    if let Err(error) = line.map_err(anyhow::Error::from).and_then(|line| line.context("the engine ended")) {
                        self.state.send_replace(State::Loading);
                        return Err(error);
                    }
                }
                job = self.jobs.recv() => {
                    let Some(job) = job else { return Ok(()) };
                    if job.events.is_closed() {
                        continue;
                    }
                    if let Err(error) = process.answer(&job, &self.shutdown).await {
                        // Before the client hears of it: what it sends next is
                        // told to wait, not queued behind a load of a minute.
                        self.state.send_replace(State::Loading);
                        let _ = job.events.send(Event::Failed(Failure::Engine(format!("{error:#}"))));
                        return Err(error);
                    }
                }
            }
        }
    }
}

struct Process {
    child: Child,
    input: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
}

impl Process {
    async fn start(config: &RunConfig) -> Result<(Process, u64)> {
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
        let mut child = command.spawn().with_context(|| config.exe.display().to_string())?;
        let input = child.stdin.take().context("no standard input")?;
        let output = child.stdout.take().context("no standard output")?;
        let mut process = Process { child, input, lines: BufReader::new(output).lines() };
        let context =
            timeout(config.ready_within(), process.ready()).await.context("the engine was not ready in time")??;
        Ok((process, context))
    }

    async fn ready(&mut self) -> Result<u64> {
        let mut takes_text = false;
        while let Some(line) = self.lines.next_line().await? {
            let mut words = line.split_ascii_whitespace();
            match words.next() {
                Some("INFO") => takes_text |= words.any(|word| word == "text_prompt=1"),
                Some("READY") => {
                    let context = words.next().and_then(|n| n.parse().ok()).context("READY names no context")?;
                    ensure!(takes_text, "this engine does not take a prompt as text (Basalt 0.4.1 and later do)");
                    ensure!(words.any(|word| word == "stop"), "this engine cannot stop a running request");
                    return Ok(context);
                }
                _ => {}
            }
        }
        let status = self.child.wait().await?;
        bail!("it ended before it was ready ({status}); its own words are above")
    }

    /// One request, to its `DONE` or `ERR`. `Err`: the process is of no more
    /// use, and the request has not been told.
    async fn answer(&mut self, job: &Job, shutdown: &CancellationToken) -> Result<()> {
        self.input.write_all(&payload(&job.request)).await?;
        self.input.flush().await?;
        let mut stopping = false;
        let mut heard = Instant::now();
        loop {
            let line = tokio::select! {
                () = job.events.closed(), if !stopping => {
                    self.stop().await?;
                    stopping = true;
                    continue;
                }
                () = job.stop.cancelled(), if !stopping => {
                    self.stop().await?;
                    stopping = true;
                    continue;
                }
                () = shutdown.cancelled(), if !stopping => {
                    self.stop().await?;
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

    async fn stop(&mut self) -> Result<()> {
        self.input.write_all(b"STOP\n").await?;
        Ok(self.input.flush().await?)
    }

    async fn quit(mut self) {
        let _ = self.input.write_all(b"QUIT\n").await;
        let _ = self.input.flush().await;
        // Read on: an engine with a full pipe would never reach the QUIT.
        let drained = async {
            while let Ok(Some(_)) = self.lines.next_line().await {}
            self.child.wait().await
        };
        if timeout(QUIT, drained).await.is_err() {
            tracing::warn!("the engine did not end in time and is killed");
            let _ = self.child.kill().await;
        }
    }
}

/// A line of a running request; `None` for what only its own server reads.
fn event(line: &str) -> Option<Event> {
    let mut words = line.split_ascii_whitespace();
    match words.next()? {
        "PT" => Some(Event::Accepted),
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
fn payload(request: &Request) -> Vec<u8> {
    let Request { prompt, max_new, sampling, grammar } = request;
    let mut line = format!("GENT {max_new} clip=1");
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
    line.push_str(&format!(" {}", prompt.text.len()));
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
        let request = Request { prompt, max_new: 7, sampling, grammar };
        String::from_utf8(payload(&request)).unwrap()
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
        assert_eq!(event("PP 40 40 1 2"), None);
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

    /// An engine that stops talking but is slow to go: whoever hears of the
    /// failure already sees the engine loading.
    #[cfg(unix)]
    #[tokio::test]
    async fn the_engine_is_loading_before_its_failure_is_told() {
        use std::os::unix::fs::PermissionsExt;
        let script = std::env::temp_dir().join(format!("basalt-http-slow-death-{}.sh", std::process::id()));
        let words = "#!/bin/sh\necho INFO text_prompt=1\necho READY 100 stop\nread line\nexec sleep 600 >&-\n";
        std::fs::write(&script, words).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
        let config = serde_json::from_value(json!({"exe": script})).unwrap();
        let shutdown = CancellationToken::new();
        let (engine, mut handle) = Engine::new(config, 1, shutdown.clone());
        let engine = tokio::spawn(engine.run());
        handle.state.wait_for(|state| *state != State::Loading).await.unwrap();
        let prompt = Prompt { text: "x".to_owned(), ..Prompt::default() };
        let request = Request { prompt, max_new: 1, sampling: Sampling::default(), grammar: None };
        let mut running = handle.submit(request).unwrap();
        let told = running.events.recv().await;
        assert!(matches!(told, Some(Event::Failed(Failure::Engine(_)))), "{told:?}");
        assert_eq!(*handle.state.borrow(), State::Loading);
        shutdown.cancel();
        engine.await.unwrap().unwrap();
        std::fs::remove_file(&script).unwrap();
    }
}
