//! The server updates itself: the real program in a folder of its own, a
//! GitHub on loopback, releases signed with a key made here, and newer versions
//! that work (`tests/fake/next.rs`) or do not.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::extract::{Request, State};
use axum::response::{IntoResponse, Redirect};
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair};

use super::*;

const NAME: &str = "basalt-http";
const NOW: &str = env!("CARGO_PKG_VERSION");
const NEXT: &str = "99.0.0";
const EXE: &str = std::env::consts::EXE_SUFFIX;
const TEXTS: [&str; 2] = ["README.md", "THIRD_PARTY_RUST.html"];

/// The repository's pages: what is published, and what was asked for.
#[derive(Default)]
struct Pages {
    latest: Option<String>,
    files: HashMap<String, Vec<u8>>,
    asked: Vec<String>,
    /// The names and values of the headers of every request.
    headers: Vec<String>,
}

struct GitHub {
    base: String,
    key: Ed25519KeyPair,
    pages: Arc<Mutex<Pages>>,
}

impl GitHub {
    async fn start() -> GitHub {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/releases", listener.local_addr().unwrap());
        let pages = Arc::new(Mutex::new(Pages::default()));
        let answer = async |State((base, pages)): State<(String, Arc<Mutex<Pages>>)>, request: Request| {
            let mut pages = pages.lock().unwrap();
            let path = request.uri().path().trim_start_matches("/releases/").to_owned();
            pages.asked.push(path.clone());
            pages.headers.extend(request.headers().iter().map(|(name, value)| format!("{name}: {value:?}")));
            let latest = path.strip_prefix("latest/download/").zip(pages.latest.as_ref());
            if let Some((file, version)) = latest {
                return Redirect::to(&format!("{base}/download/v{version}/{file}")).into_response();
            }
            pages.files.get(&path).cloned().map_or(StatusCode::NOT_FOUND.into_response(), IntoResponse::into_response)
        };
        let router = axum::Router::new().fallback(answer).with_state((base.clone(), pages.clone()));
        let listener = listener.into_std().unwrap();
        // A thread of its own: a test waits for `update` by hand on the test's.
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            runtime.block_on(async {
                axum::serve(tokio::net::TcpListener::from_std(listener).unwrap(), router).await.unwrap();
            });
        });
        GitHub { base, key: key(), pages }
    }

    /// `version` with `program` in its archive for this system, signed.
    fn publish(&self, version: &str, program: &Path) {
        let archive = archive(program);
        let release = self.signed(&release(version, &archive));
        self.put(version, &archive, &release);
    }

    fn put(&self, version: &str, archive: &[u8], release: &Value) {
        let mut pages = self.pages.lock().unwrap();
        pages.files.insert(format!("download/v{version}/{}", archive_name()), archive.to_vec());
        pages.files.insert(format!("download/v{version}/release.json"), release.to_string().into_bytes());
        pages.latest = Some(version.to_owned());
    }

    fn signed(&self, release: &Value) -> Value {
        signed(release, &self.key, "test")
    }

    /// How often a path with this end was asked for.
    fn asked(&self, end: &str) -> usize {
        self.pages.lock().unwrap().asked.iter().filter(|path| path.ends_with(end)).count()
    }

    /// The server has asked twice more: what it found before is dealt with.
    async fn asked_again(&self) {
        let before = self.asked("latest/download/release.json");
        until(async || self.asked("latest/download/release.json") >= before + 2).await;
    }

    fn settings(&self) -> Value {
        let public: String = self.key.public_key().as_ref().iter().map(|byte| format!("{byte:02x}")).collect();
        json!({"releases": self.base, "keys": format!("test {public}"), "every_ms": 20, "quiet_ms": 0, "stands": false})
    }
}

fn key() -> Ed25519KeyPair {
    let document = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
    Ed25519KeyPair::from_pkcs8(document.as_ref()).unwrap()
}

fn signed(release: &Value, key: &Ed25519KeyPair, id: &str) -> Value {
    let signature = BASE64_STANDARD.encode(key.sign(sorted(release).to_string().as_bytes()));
    let mut release = release.clone();
    release["signatures"] = json!([{"kid": id, "alg": "ed25519", "sig": signature}]);
    release
}

/// The canonical form of what these releases hold: only the names' order.
fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(members) => {
            let mut members: Vec<_> = members.iter().map(|(name, value)| (name.clone(), sorted(value))).collect();
            members.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(members.into_iter().collect())
        }
        Value::Array(items) => items.iter().map(sorted).collect(),
        other => other.clone(),
    }
}

fn platform() -> String {
    let arch = if cfg!(target_arch = "x86_64") { "x64" } else { "arm64" };
    format!("{}-{arch}", std::env::consts::OS)
}

fn archive_name() -> String {
    format!("{NAME}-{}.{}", platform(), if cfg!(windows) { "zip" } else { "tar.gz" })
}

fn release(version: &str, archive: &[u8]) -> Value {
    let sha256: String = Sha256::digest(archive).iter().map(|byte| format!("{byte:02x}")).collect();
    let folder = format!("{NAME}-{}", platform());
    let file = json!({
        "platform": platform(),
        "name": archive_name(),
        "size": archive.len(),
        "sha256": sha256,
        "path": format!("{folder}/{NAME}{EXE}"),
    });
    let other = json!({"platform": "other", "name": "x", "size": 1, "sha256": "", "path": "x/x"});
    json!({"schema": 1, "kind": "mnemovi-companion", "name": NAME, "version": version, "files": [other, file]})
}

/// An archive as a release has it: one folder with the program and its texts.
fn archive(program: &Path) -> Vec<u8> {
    let folder = format!("{NAME}-{}", platform());
    let mut files = vec![(format!("{folder}/{NAME}{EXE}"), std::fs::read(program).unwrap())];
    files.extend(TEXTS.map(|text| (format!("{folder}/{text}"), format!("{text} of the next").into_bytes())));
    #[cfg(not(windows))]
    {
        let packed = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut archive = tar::Builder::new(packed);
        for (path, bytes) in files {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o755);
            archive.append_data(&mut header, path, bytes.as_slice()).unwrap();
        }
        archive.into_inner().unwrap().finish().unwrap()
    }
    #[cfg(windows)]
    {
        use std::io::Write;
        let mut archive = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for (path, bytes) in files {
            archive.start_file(path, zip::write::SimpleFileOptions::default()).unwrap();
            archive.write_all(&bytes).unwrap();
        }
        archive.finish().unwrap().into_inner()
    }
}

/// The program, in a folder of its own with the last version's texts.
struct Installed {
    dir: PathBuf,
    folder: PathBuf,
    env: Vec<(String, String)>,
}

impl Installed {
    fn new(name: &str, github: &GitHub) -> Installed {
        let dir = scratch(&format!("update-{name}"));
        let folder = dir.join("program");
        std::fs::create_dir(&folder).unwrap();
        std::fs::copy(env!("CARGO_BIN_EXE_basalt-http"), folder.join(format!("{NAME}{EXE}"))).unwrap();
        for text in TEXTS {
            std::fs::write(folder.join(text), format!("{text} of this one")).unwrap();
        }
        let mut installed = Installed { dir, folder, env: Vec::new() };
        installed.set(github.settings());
        installed
    }

    fn set(&mut self, settings: Value) {
        self.env("BASALT_HTTP_UPDATE_TEST", &settings.to_string());
    }

    fn env(&mut self, name: &str, value: &str) {
        self.env.push((name.to_owned(), value.to_owned()));
    }

    fn program(&self) -> PathBuf {
        self.folder.join(format!("{NAME}{EXE}"))
    }

    fn text(&self, name: &str) -> String {
        std::fs::read_to_string(self.folder.join(name)).unwrap()
    }

    /// What `program` says of itself.
    fn version(&self, program: &str) -> String {
        let program = self.folder.join(format!("{program}{EXE}"));
        let out = started(Command::new(program).arg("--version").stdout(Stdio::piped())).wait_with_output().unwrap();
        String::from_utf8(out.stdout).unwrap().trim().replace("basalt-http ", "")
    }

    /// `update` by hand: its exit code and what it says.
    fn update(&self, options: &[&str]) -> (i32, String) {
        let mut command = Command::new(self.program());
        command.arg("update").args(options).envs(self.env.iter().cloned());
        let out = started(command.stdout(Stdio::piped()).stderr(Stdio::piped())).wait_with_output().unwrap();
        (out.status.code().unwrap(), String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned())
    }

    fn serve(&self, options: &[&str], engine_env: &[(&str, &str)]) -> Updated<'_> {
        let described = command(&self.dir, options, engine_env);
        let mut command = Command::new(self.program());
        command.args(described.get_args());
        for (name, value) in described.get_envs() {
            match value {
                Some(value) => command.env(name, value),
                None => command.env_remove(name),
            };
        }
        command.env("BASALT_HTTP_UPDATE", "auto").envs(self.env.iter().cloned());
        let mut child = started(command.stdin(Stdio::piped()).stderr(Stdio::piped()));
        let lines = Arc::new(Mutex::new(Vec::new()));
        let (stderr, log) = (child.stderr.take().unwrap(), lines.clone());
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                log.lock().unwrap().push(line);
            }
        });
        let client = Client::builder().timeout(PATIENCE).build().unwrap();
        Updated { installed: self, child, lines, client }
    }
}

impl Drop for Installed {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A program that was only just written may still be held open for writing by a
/// child of another test, until that child is what it is to be.
fn started(command: &mut Command) -> Child {
    let since = std::time::Instant::now();
    loop {
        match command.spawn() {
            Err(error) if error.kind() == std::io::ErrorKind::ExecutableFileBusy && since.elapsed() < PATIENCE => {
                std::thread::sleep(Duration::from_millis(5));
            }
            spawned => return spawned.unwrap(),
        }
    }
}

/// The server, whichever version it is by now.
struct Updated<'a> {
    installed: &'a Installed,
    child: Child,
    lines: Arc<Mutex<Vec<String>>>,
    client: Client,
}

impl Updated<'_> {
    fn log(&self, words: &str) -> usize {
        self.lines.lock().unwrap().iter().filter(|line| line.contains(words)).count()
    }

    /// Where it listens now. Each start takes another port.
    fn base(&self) -> Option<String> {
        let lines = self.lines.lock().unwrap();
        lines.iter().rev().find_map(|line| Some(line.split_once("listening on ")?.1.trim().to_owned()))
    }

    async fn status(&self) -> Option<Value> {
        let status = self.client.get(format!("{}/v1/status", self.base()?)).send().await.ok()?;
        status.json().await.ok()
    }

    async fn until(&self, what: &str, holds: impl Fn(&Value) -> bool) {
        let waited = tokio::time::timeout(PATIENCE, async {
            while !self.status().await.is_some_and(|status| holds(&status)) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        if waited.await.is_err() {
            panic!("{what} never came to be: {:?}\n{}", self.status().await, self.lines.lock().unwrap().join("\n"));
        }
    }

    async fn until_ready(&self, version: &str) {
        self.until(version, |status| status["version"] == version && status["status"] == "loaded").await;
    }

    async fn until_waits_for(&self, version: &str, what: &str) {
        let update = json!({"version": version, "waits_for": what});
        self.until(what, |status| status["update"] == update).await;
    }

    fn post(&self, path: &str, body: &Value) -> reqwest::RequestBuilder {
        self.client.post(format!("{}{path}", self.base().unwrap())).json(body)
    }

    /// An answer, and the process that gave it.
    async fn ask(&self, words: &str) -> u32 {
        let answer = self.post("/v1/chat/completions", &user(words)).send().await.unwrap();
        let answer: Value = answer.json().await.unwrap();
        assert_eq!(answer["choices"][0]["message"]["content"], words, "{answer}");
        answer["id"].as_str().unwrap().split('-').nth(1).unwrap().parse().unwrap()
    }

    fn engine(&self) -> Vec<String> {
        let log = std::fs::read_to_string(self.installed.dir.join("engine.log")).unwrap_or_default();
        log.lines().map(str::to_owned).collect()
    }
}

impl Drop for Updated<'_> {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn next() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_basalt-http-next"))
}

#[tokio::test]
async fn a_newer_version_goes_on_in_a_quiet_moment_with_the_model_as_it_was() {
    // As on Unix, and as on Windows.
    for stands in if cfg!(windows) { &[true][..] } else { &[false, true] } {
        for loaded in [true, false] {
            let github = GitHub::start().await;
            let mut installed = Installed::new(&format!("quiet-{stands}-{loaded}"), &github);
            let mut settings = github.settings();
            settings["stands"] = json!(stands);
            installed.set(settings);
            // The model is not as the options have it: loaded or unloaded since.
            let server = installed.serve(if loaded { &["--unloaded"] } else { &[] }, &[]);
            let start = if loaded { "unloaded" } else { "loaded" };
            server.until(start, |status| status["status"] == start).await;
            let order = if loaded { "/v1/load" } else { "/v1/unload" };
            assert_eq!(server.post(order, &json!({})).send().await.unwrap().status(), StatusCode::OK);
            let status = server.status().await.unwrap();
            assert_eq!((&status["version"], &status["update"]), (&json!(NOW), &Value::Null));

            github.publish(NEXT, next());
            let end = if loaded { "loaded" } else { "unloaded" };
            server.until(end, |status| status["version"] == NEXT && status["status"] == end).await;
            // The engine was ended first, as at any end.
            let engine: &[&str] = if loaded { &["START", "QUIT", "START"] } else { &["START", "QUIT"] };
            assert_eq!(server.engine(), engine);
            assert_eq!((installed.version(NAME), installed.version("basalt-http.previous")), (NEXT.into(), NOW.into()));
            for text in TEXTS {
                assert_eq!(installed.text(text), format!("{text} of the next"));
            }
            until(async || !installed.folder.join("basalt-http.update.json").exists()).await;
            let process = server.ask("hello").await;
            assert_eq!(process == server.child.id(), !stands, "{process}");
            // Nothing of the server or the machine is told.
            let headers = github.pages.lock().unwrap().headers.clone();
            let bare = |header: &String| {
                ["host: ", "accept: \"*/*\"", "user-agent: \"basalt-http\""].iter().any(|bare| header.starts_with(bare))
            };
            assert!(headers.iter().all(bare), "{headers:?}");
        }
    }
}

/// While it stands for the server, the first process ends when the server does,
/// with its exit code, and the server ends when the first process does.
#[tokio::test]
async fn a_process_that_stands_for_the_server_ends_with_it() {
    let github = GitHub::start().await;
    let mut installed = Installed::new("stands", &github);
    let mut settings = github.settings();
    settings["stands"] = json!(true);
    installed.set(settings);
    let mut server = installed.serve(&[], &[]);
    github.publish(NEXT, next());
    server.until_ready(NEXT).await;
    server.child.kill().unwrap();
    server.child.wait().unwrap();
    until(async || server.engine().last().is_some_and(|line| line == "QUIT")).await;
    until(async || server.log("standard input is closed") == 1).await;
}

#[tokio::test]
async fn a_server_at_work_is_not_restarted_and_a_version_that_waits_gives_way_to_a_newer_one() {
    let github = GitHub::start().await;
    let mut installed = Installed::new("busy", &github);
    installed.env("FAKE_VERSION", "98.0.0");
    let server = installed.serve(&[], &[]);
    server.until_ready(NOW).await;
    let answer = tokio::spawn(server.post("/v1/chat/completions", &user("forever")).send());
    until(async || server.engine().iter().any(|line| line.starts_with("GENT"))).await;
    github.publish("98.0.0", Path::new(env!("CARGO_BIN_EXE_basalt-http-fake")));
    server.until_waits_for("98.0.0", "requests").await;
    github.publish(NEXT, next());
    server.until_waits_for(NEXT, "requests").await;
    // Lent before the answer's end, so no moment between the two is quiet.
    let lend = |mib: Value| server.post("/v1/vram", &json!({"reserve_mib": mib})).send();
    let lent = tokio::spawn(lend(json!(2500)));
    until(async || server.log("/v1/vram") == 1).await;
    answer.abort();
    assert_eq!(lent.await.unwrap().unwrap().status(), StatusCode::OK);
    server.until_waits_for(NEXT, "vram").await;
    github.asked_again().await;
    assert_eq!(server.status().await.unwrap()["version"], NOW);
    assert_eq!(lend(Value::Null).await.unwrap().status(), StatusCode::OK);
    server.until_ready(NEXT).await;
    assert_eq!(installed.version("basalt-http.previous"), NOW);
}

#[tokio::test]
async fn a_request_keeps_the_server_as_it_is_for_a_while() {
    let github = GitHub::start().await;
    let mut installed = Installed::new("while", &github);
    let mut settings = github.settings();
    settings["quiet_ms"] = json!(600_000);
    installed.set(settings);
    let server = installed.serve(&[], &[]);
    server.until_ready(NOW).await;
    server.ask("hello").await;
    github.publish(NEXT, next());
    server.until_waits_for(NEXT, "quiet").await;
    github.asked_again().await;
    assert_eq!(server.ask("hello").await, server.child.id());
}

/// Whatever is wrong with it, a release that is not what was signed changes
/// nothing, and is told of once.
#[tokio::test]
async fn a_release_that_is_not_to_be_believed_changes_nothing() {
    let github = GitHub::start().await;
    let good = archive(next());
    let mut other = good.clone();
    *other.last_mut().unwrap() ^= 1;
    let named = |name: &str| {
        let mut release = release(NEXT, &good);
        release["name"] = json!(name);
        github.signed(&release)
    };
    let mut altered = github.signed(&release("98.0.0", &good));
    altered["version"] = json!(NEXT);
    let mut unsigned = github.signed(&release(NEXT, &good));
    unsigned["signatures"] = json!([]);
    let cases = [
        ("altered-archive", &other, named(NAME), "is not the file that was signed"),
        ("longer-archive", &[&good[..], b"x"].concat(), named(NAME), "is not the file that was signed"),
        ("altered-release", &good, altered, "is not what was signed"),
        ("unknown-key", &good, signed(&release(NEXT, &good), &key(), "another"), "no key that is known"),
        ("wrong-key", &good, signed(&release(NEXT, &good), &key(), "test"), "is not what was signed"),
        ("unsigned", &good, unsigned, "no key that is known"),
        ("another-program", &good, named("strata-http"), "is of strata-http"),
        ("another-version", &good, github.signed(&release("98.0.0", &good)), "it is not 98.0.0"),
    ];
    for (name, archive, release, why) in cases {
        github.put(release["version"].as_str().unwrap(), archive, &release);
        let installed = Installed::new(name, &github);
        let server = installed.serve(&[], &[]);
        server.until_ready(NOW).await;
        until(async || server.log(why) == 1).await;
        github.asked_again().await;
        assert_eq!((server.log("no update"), server.log(why)), (1, 1), "{name}");
        assert_eq!(server.ask("hello").await, server.child.id(), "{name}");
        assert_eq!(installed.version(NAME), NOW, "{name}");
        assert!(!installed.folder.join(format!("basalt-http.previous{EXE}")).exists(), "{name}");
        let (code, words) = installed.update(&[]);
        assert!(code == 2 && words.contains(why), "{name}: {code} {words}");
        assert_eq!(installed.version(NAME), NOW, "{name}");
    }
}

#[tokio::test]
async fn an_older_version_and_none_at_all_are_no_update_and_no_error() {
    let github = GitHub::start().await;
    let installed = Installed::new("older", &github);
    let server = installed.serve(&[], &[]);
    server.until_ready(NOW).await;
    github.asked_again().await;
    assert_eq!(installed.update(&["--check"]).0, 0);
    for version in ["0.0.1", NOW] {
        github.publish(version, next());
        github.asked_again().await;
        assert_eq!(installed.update(&["--check"]).0, 0);
        assert_eq!(installed.update(&[]).0, 0);
    }
    assert_eq!(github.asked(&archive_name()), 0);
    assert_eq!((server.log("no update"), server.log("is out")), (0, 0));
    assert_eq!(server.status().await.unwrap()["update"], Value::Null);
}

/// Its own error, its own panic, options it does not know, an engine that does
/// not start with it: the one before it goes on, and does not try it again.
#[tokio::test]
async fn a_version_that_does_not_serve_gives_way_to_the_one_before_it() {
    let once = std::env::temp_dir().join(format!("basalt-http-broken-once-{}", std::process::id()));
    for fails in ["error", "panic", "arguments", "engine"] {
        let github = GitHub::start().await;
        let mut installed = Installed::new(&format!("fails-{fails}"), &github);
        if fails != "engine" {
            installed.env("NEXT_FAILS", fails);
        }
        let server = installed.serve(&[], &[("FAKE_BROKEN_ONCE", once.to_str().unwrap())]);
        server.until_ready(NOW).await;
        if fails == "engine" {
            std::fs::write(&once, "").unwrap();
        }
        github.publish(NEXT, next());
        until(async || server.log("listening on") == if fails == "engine" { 3 } else { 2 }).await;
        server.until_ready(NOW).await;
        assert_eq!(server.log(&format!("the version before {NEXT} is put back")), 1, "{fails}");
        assert_eq!(installed.version(NAME), NOW, "{fails}");
        github.asked_again().await;
        assert_eq!(github.asked(&archive_name()), 1, "{fails}");
        let process = server.ask("hello").await;
        assert!(cfg!(windows) || process == server.child.id(), "{fails}");
        // One that is newer still is.
        installed_after_all(&github, &server).await;
    }
}

async fn installed_after_all(github: &GitHub, server: &Updated<'_>) {
    // The same program: it says 99.0.0 of itself, so as 99.0.1 it is refused.
    github.publish("99.0.1", next());
    until(async || server.log("it is not 99.0.1") == 1).await;
    assert_eq!(github.asked(&archive_name()), 2);
}

/// One that dies with no word is put back by the next start, whoever's it is.
#[tokio::test]
async fn a_version_that_crashed_gives_way_at_the_next_start() {
    let github = GitHub::start().await;
    let mut installed = Installed::new("crash", &github);
    installed.env("NEXT_FAILS", "abort");
    let mut server = installed.serve(&[], &[]);
    server.until_ready(NOW).await;
    github.publish(NEXT, next());
    until(async || server.child.try_wait().unwrap().is_some()).await;
    assert_eq!(installed.version(NAME), NEXT);
    // An order by hand meanwhile is no start.
    assert_eq!(installed.update(&["--check"]).0, 0);

    let server = installed.serve(&[], &[]);
    server.until_ready(NOW).await;
    assert_eq!(server.log("ended before it served"), 1);
    github.asked_again().await;
    assert_eq!(github.asked(&archive_name()), 1);
    assert_eq!(installed.version(NAME), NOW);
}

/// Stopped while its model loads, it has not failed.
#[cfg(unix)]
#[tokio::test]
async fn a_version_that_is_stopped_before_it_serves_is_not_put_back() {
    let github = GitHub::start().await;
    let installed = Installed::new("stopped", &github);
    let gate = installed.dir.join("gate");
    let engine_env = [("FAKE_LOADING", gate.to_str().unwrap())];
    let mut server = installed.serve(&[], &engine_env);
    server.until_ready(NOW).await;
    std::fs::write(&gate, "").unwrap();
    github.publish(NEXT, next());
    server.until("loading", |status| status["version"] == NEXT && status["status"] == "loading").await;
    let pid = server.child.id().to_string();
    assert!(Command::new("kill").args(["-TERM", &pid]).status().unwrap().success());
    until(async || server.child.try_wait().unwrap().is_some()).await;
    std::fs::remove_file(&gate).unwrap();
    let server = installed.serve(&[], &engine_env);
    server.until_ready(NEXT).await;
}

#[tokio::test]
async fn notify_and_a_folder_that_cannot_be_written_only_tell() {
    for name in ["notify", "read-only"] {
        let github = GitHub::start().await;
        let mut installed = Installed::new(name, &github);
        if name == "notify" {
            installed.env("BASALT_HTTP_UPDATE", name);
        } else {
            writable(&installed.folder, false);
            // Windows has no such folder, and root writes to any.
            if std::fs::write(installed.folder.join("x"), "").is_ok() {
                continue;
            }
        }
        github.publish(NEXT, next());
        let server = installed.serve(&[], &[]);
        server.until_waits_for(NEXT, "install").await;
        github.asked_again().await;
        assert_eq!(server.log("99.0.0 is out and is there to be installed"), 1);
        assert_eq!(server.log("cannot be written"), usize::from(name == "read-only"));
        assert_eq!(github.asked(&archive_name()), 0);
        assert_eq!(server.ask("hello").await, server.child.id());
        if name == "read-only" {
            assert_eq!(installed.update(&[]).0, 2);
            writable(&installed.folder, true);
        }
    }
}

fn writable(folder: &Path, writable: bool) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = if writable { 0o755 } else { 0o555 };
        std::fs::set_permissions(folder, std::fs::Permissions::from_mode(mode)).unwrap();
    }
    #[cfg(windows)]
    let _ = (folder, writable);
}

#[tokio::test]
async fn off_and_a_server_that_another_program_started_ask_nobody() {
    let github = GitHub::start().await;
    github.publish(NEXT, next());
    for options in [&["--update", "off"][..], &["--until-stdin-closes"]] {
        let installed = Installed::new("off", &github);
        let server = installed.serve(options, &[]);
        server.until_ready(NOW).await;
        for _ in 0..20 {
            server.ask("hello").await;
        }
        assert_eq!(server.status().await.unwrap()["update"], Value::Null);
    }
    assert_eq!(github.asked(""), 0);
}

#[tokio::test]
async fn by_hand_it_is_checked_and_installed_beside_a_server_that_runs() {
    let github = GitHub::start().await;
    github.publish(NEXT, next());
    let mut installed = Installed::new("by-hand", &github);
    installed.env("BASALT_HTTP_UPDATE", "off");
    let server = installed.serve(&[], &[]);
    server.until_ready(NOW).await;
    let (code, words) = installed.update(&["--check"]);
    assert_eq!((code, words.trim()), (1, format!("basalt-http 99.0.0 is out; this is {NOW}").as_str()));
    let (code, words) = installed.update(&[]);
    assert!(code == 0 && words.contains("Restart the server if it runs"), "{code} {words}");
    assert_eq!((installed.version(NAME), installed.version("basalt-http.previous")), (NEXT.into(), NOW.into()));
    assert_eq!(server.status().await.unwrap()["version"], NOW);
    assert_eq!(server.ask("hello").await, server.child.id());
    assert_eq!(installed.update(&[]).0, 0);
    drop(server);
    installed.env("BASALT_HTTP_UPDATE", "auto");
    let server = installed.serve(&[], &[]);
    server.until_ready(NEXT).await;
}

/// A server that has an update by hand under it takes that file, and keeps the
/// version before it as `.previous`, not the same one twice.
#[tokio::test]
async fn a_file_that_is_there_already_is_not_put_twice() {
    let github = GitHub::start().await;
    let installed = Installed::new("twice", &github);
    let server = installed.serve(&[], &[]);
    server.until_ready(NOW).await;
    let answer = tokio::spawn(server.post("/v1/chat/completions", &user("forever")).send());
    until(async || server.engine().iter().any(|line| line.starts_with("GENT"))).await;
    github.publish(NEXT, next());
    server.until_waits_for(NEXT, "requests").await;
    assert_eq!(installed.update(&[]).0, 0);
    answer.abort();
    server.until_ready(NEXT).await;
    assert_eq!(installed.version("basalt-http.previous"), NOW);
}
