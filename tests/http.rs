//! The server as a client meets it: the real program over HTTP, with a fake
//! engine behind it and a model file of 260 tokens.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use base64::prelude::{Engine as _, BASE64_STANDARD};
use reqwest::{Client, Response, StatusCode};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

#[path = "http/update.rs"]
mod update;

/// Long enough for any machine: it ends a test that hangs, and times nothing.
const PATIENCE: Duration = Duration::from_secs(60);

struct Server {
    child: Child,
    base: String,
    dir: PathBuf,
    client: Client,
}

impl Server {
    fn start(name: &str, options: &[&str], engine_env: &[(&str, &str)], env: &[(&str, &str)]) -> Server {
        let dir = scratch(name);
        let mut command = command(&dir, options, engine_env);
        let mut child = command.envs(env.iter().copied()).spawn().unwrap();
        let mut log = BufReader::new(child.stderr.take().unwrap());
        let base = loop {
            let mut line = String::new();
            assert_ne!(log.read_line(&mut line).unwrap(), 0, "the server ended before it listened");
            if let Some((_, address)) = line.split_once("listening on ") {
                break address.trim().to_owned();
            }
        };
        std::thread::spawn(move || std::io::copy(&mut log, &mut std::io::sink()));
        Server { child, base, dir, client: Client::builder().timeout(PATIENCE).build().unwrap() }
    }

    async fn ready(name: &str, options: &[&str]) -> Server {
        let server = Server::start(name, options, &[], &[]);
        server.until_ready().await;
        server
    }

    async fn until_ready(&self) {
        until(async || self.get("/health").await.status() == StatusCode::OK).await;
    }

    async fn get(&self, path: &str) -> Response {
        self.client.get(format!("{}{path}", self.base)).send().await.unwrap()
    }

    fn chat(&self, body: &Value) -> reqwest::RequestBuilder {
        self.client.post(format!("{}/v1/chat/completions", self.base)).json(body)
    }

    async fn ask(&self, body: Value) -> (StatusCode, Value) {
        let response = self.chat(&body).send().await.unwrap();
        (response.status(), response.json().await.unwrap())
    }

    async fn order(&self, path: &str, body: Value) -> (StatusCode, Value) {
        let response = self.client.post(format!("{}{path}", self.base)).json(&body).send().await.unwrap();
        (response.status(), response.json().await.unwrap())
    }

    async fn status(&self) -> Value {
        self.get("/v1/status").await.json().await.unwrap()
    }

    /// The lines the engine was sent, and `START` for each time it started.
    fn sent(&self) -> Vec<String> {
        let log = std::fs::read_to_string(self.dir.join("engine.log")).unwrap_or_default();
        log.lines().map(str::to_owned).collect()
    }

    fn count(&self, line: &str) -> usize {
        self.sent().iter().filter(|sent| sent.starts_with(line)).count()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("basalt-http-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn command(dir: &Path, options: &[&str], engine_env: &[(&str, &str)]) -> Command {
    let model = dir.join("tiny.basalt");
    std::fs::write(&model, model_file()).unwrap();
    let mut env = serde_json::Map::new();
    env.insert("FAKE_LOG".into(), json!(dir.join("engine.log")));
    for (key, value) in engine_env {
        env.insert((*key).into(), json!(value));
    }
    let config = dir.join("run.json");
    let run = json!({
        "exe": env!("CARGO_BIN_EXE_basalt-http-fake"),
        "args": ["--model", model, "--grammar", "on", "--vision"],
        "env": env,
        "model_name": "tiny",
    });
    std::fs::write(&config, run.to_string()).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_basalt-http"));
    command
        .arg("--config")
        .arg(config)
        .args(options)
        .env_remove("BASALT_HTTP_API_KEY")
        .env("BASALT_HTTP_BIND", "127.0.0.1:0")
        .env("BASALT_HTTP_UPDATE", "off")
        .env("RUST_LOG", "info")
        .env("NO_COLOR", "1")
        .stdin(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

/// A Basalt model file of one part: a token for every byte, then the markers
/// from `<|im_start|>` (256) on, each section with its sha256.
fn model_file() -> Vec<u8> {
    let mut vocab = serde_json::Map::new();
    let mut shifted = 255;
    for byte in 0..=255u32 {
        let code = if matches!(byte, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
            byte
        } else {
            shifted += 1;
            shifted
        };
        vocab.insert(char::from_u32(code).unwrap().to_string(), json!(byte));
    }
    let mut types = vec![1; 256];
    let special = [
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<think>", 4),
        ("</think>", 4),
        ("<|vision_start|>", 3),
        ("<|image_pad|>", 3),
        ("<|vision_end|>", 3),
    ];
    for (id, (token, kind)) in special.into_iter().enumerate() {
        vocab.insert(token.to_owned(), json!(256 + id));
        types.push(kind);
    }
    let meta = json!({"gguf_kv": {
        "tokenizer.chat_protocol": "qwen4",
        "general.sampling.temp": 1.0,
        "general.sampling.top_p": 0.95,
    }});
    let sections = [
        ("tokenizer/vocab.json", Value::Object(vocab).to_string()),
        ("tokenizer/token_type.json", json!(types).to_string()),
        ("tokenizer/merges.txt", String::new()),
        ("tokenizer/tokenizer.json", json!({"model": "gpt2", "pre": "qwen4"}).to_string()),
        ("meta", meta.to_string()),
    ];
    let mut file = vec![0; 64 << 10];
    file[..8].copy_from_slice(b"BASALTMF");
    file[8..12].copy_from_slice(&2u32.to_le_bytes());
    file[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    for (at, (name, body)) in sections.iter().enumerate() {
        let entry = 64 + at * 128;
        let offset = file.len() as u64;
        file[entry..entry + name.len()].copy_from_slice(name.as_bytes());
        file[entry + 64..entry + 72].copy_from_slice(&offset.to_le_bytes());
        file[entry + 72..entry + 80].copy_from_slice(&(body.len() as u64).to_le_bytes());
        file[entry + 80..entry + 112].copy_from_slice(&Sha256::digest(body.as_bytes()));
        file.extend_from_slice(body.as_bytes());
    }
    file
}

async fn until(mut holds: impl AsyncFnMut() -> bool) {
    let waited = tokio::time::timeout(PATIENCE, async {
        while !holds().await {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    });
    waited.await.expect("it never came to be");
}

fn user(text: &str) -> Value {
    json!({"model": "qwen4", "messages": [{"role": "user", "content": text}]})
}

fn with(text: &str, field: &str, value: Value) -> Value {
    let mut body = user(text);
    body[field] = value;
    body
}

/// A stream's events: every `data:` line.
async fn events(response: Response) -> Vec<String> {
    let text = response.text().await.unwrap();
    text.lines().filter_map(|line| line.strip_prefix("data: ")).map(str::to_owned).collect()
}

fn content(events: &[String]) -> String {
    events
        .iter()
        .filter_map(|event| serde_json::from_str::<Value>(event).ok())
        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str().map(str::to_owned))
        .collect()
}

async fn assert_come_back(response: Response) {
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(response.headers().contains_key("retry-after"));
    let error: Value = response.json().await.unwrap();
    assert_eq!(error["error"]["type"], "server_error");
}

#[tokio::test]
async fn an_answer_comes_whole_in_openais_shape() {
    let server = Server::ready("whole", &[]).await;
    let (status, answer) = server.ask(with("Привет, 🙂", "temperature", json!(0.2))).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(answer["object"], "chat.completion");
    assert_eq!(answer["model"], "tiny");
    assert_eq!(answer["choices"][0]["message"], json!({"role": "assistant", "content": "Привет, 🙂"}));
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
    let usage = |field: &str| answer["usage"][field].as_u64().unwrap();
    assert_eq!(usage("completion_tokens"), "Привет, 🙂".len() as u64 + 1);
    assert_eq!(usage("total_tokens"), usage("prompt_tokens") + usage("completion_tokens"));
    assert_eq!(answer["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
    // The request's own field, the model's for what it leaves out.
    let line = server.sent().pop().unwrap();
    assert!(line.contains(" clip=1 temperature=0.2 top_p=0.95 "), "{line}");
}

#[tokio::test]
async fn an_answer_streams_and_ends_with_its_usage_and_done() {
    let server = Server::ready("stream", &[]).await;
    let mut body = with("Привет, 🙂", "stream", json!(true));
    body["stream_options"] = json!({"include_usage": true});
    let response = server.chat(&body).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let events = events(response).await;
    assert_eq!(content(&events), "Привет, 🙂");
    let (done, rest) = events.split_last().unwrap();
    assert_eq!(done, "[DONE]");
    let parsed: Vec<Value> = rest.iter().map(|event| serde_json::from_str(event).unwrap()).collect();
    assert_eq!(parsed[0]["choices"][0]["delta"]["role"], "assistant");
    let [.., last, usage] = parsed.as_slice() else { panic!("{parsed:?}") };
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(usage["choices"], json!([]));
    assert!(usage["usage"]["completion_tokens"].as_u64() > Some(0));
}

#[tokio::test]
async fn a_cap_ends_an_answer_by_length() {
    let server = Server::ready("length", &[]).await;
    let (_, answer) = server.ask(with("abcdef", "max_tokens", json!(3))).await;
    assert_eq!(answer["choices"][0]["message"]["content"], "abc");
    assert_eq!(answer["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn a_stop_sequence_ends_the_answer_and_the_engines_work() {
    let server = Server::ready("stop", &[]).await;
    // The fake engine writes this text and then "x" until it is stopped.
    let (_, answer) = server.ask(with("forever END", "stop", json!(["END"]))).await;
    assert_eq!(answer["choices"][0]["message"]["content"], "forever ");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
    assert_eq!(server.count("STOP"), 1);
    assert_eq!(server.ask(user("next")).await.0, StatusCode::OK);
}

#[tokio::test]
async fn a_client_that_leaves_stops_the_engine() {
    let server = Server::ready("leaves", &[]).await;
    for stream in [false, true] {
        let before = (server.count("GENT"), server.count("STOP"));
        let asked = tokio::spawn(server.chat(&with("forever", "stream", json!(stream))).send());
        until(async || server.count("GENT") == before.0 + 1).await;
        if stream {
            drop(asked.await.unwrap().unwrap());
        } else {
            asked.abort();
        }
        until(async || server.count("STOP") == before.1 + 1).await;
    }
    let (status, answer) = server.ask(user("next")).await;
    assert_eq!((status, &answer["choices"][0]["message"]["content"]), (StatusCode::OK, &json!("next")));
}

#[tokio::test]
async fn a_request_past_a_full_queue_is_told_to_come_back() {
    let server = Server::ready("full", &["--queue", "1"]).await;
    let running = tokio::spawn(server.chat(&user("forever")).send());
    until(async || server.count("GENT") == 1).await;
    // One of the two waits, whichever came first; the other is refused.
    let (mut a, mut b) = (tokio::spawn(server.chat(&user("a")).send()), tokio::spawn(server.chat(&user("b")).send()));
    let (refused, waiting) = tokio::select! {
        response = &mut a => (response, b),
        response = &mut b => (response, a),
    };
    assert_come_back(refused.unwrap().unwrap()).await;
    running.abort();
    assert_eq!(waiting.await.unwrap().unwrap().status(), StatusCode::OK);
    assert_eq!(server.count("GENT"), 2);
}

#[tokio::test]
async fn a_request_that_waits_too_long_is_told_so_and_never_run() {
    let server = Server::ready("wait", &["--queue-wait", "2"]).await;
    let running = tokio::spawn(server.chat(&user("forever")).send());
    until(async || server.count("GENT") == 1).await;
    assert_come_back(server.chat(&user("a")).send().await.unwrap()).await;
    running.abort();
    until(async || server.count("STOP") == 1).await;
    assert_eq!(server.ask(user("b")).await.0, StatusCode::OK);
    assert_eq!(server.count("GENT"), 2);
}

#[tokio::test]
async fn while_the_engine_loads_health_and_requests_say_so() {
    let gate = std::env::temp_dir().join(format!("basalt-http-gate-{}", std::process::id()));
    std::fs::write(&gate, "").unwrap();
    let server = Server::start("loading", &[], &[("FAKE_LOADING", gate.to_str().unwrap())], &[]);
    assert_eq!(server.get("/health").await.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_come_back(server.chat(&user("hi")).send().await.unwrap()).await;
    std::fs::remove_file(&gate).unwrap();
    server.until_ready().await;
    assert_eq!(server.ask(user("hi")).await.0, StatusCode::OK);
}

#[tokio::test]
async fn what_the_engine_refuses_is_the_clients_error() {
    let server = Server::ready("refused", &[]).await;
    for stream in [false, true] {
        let (status, answer) = server.ask(with("too long", "stream", json!(stream))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(answer["error"]["code"], "context_length_exceeded");
        assert_eq!(answer["error"]["message"], "the prompt leaves no room");
        let (status, answer) = server.ask(with("bad schema", "stream", json!(stream))).await;
        assert_eq!((status, &answer["error"]["message"]), (StatusCode::BAD_REQUEST, &json!("grammar: no such type")));
    }
    let response = server.client.post(format!("{}/v1/chat/completions", server.base));
    let response = response.header("content-type", "application/json").body("{").send().await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(response.json::<Value>().await.unwrap()["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn an_engine_that_dies_fails_its_request_and_is_started_again() {
    let gate = std::env::temp_dir().join(format!("basalt-http-dies-gate-{}", std::process::id()));
    let server = Server::start("dies", &[], &[("FAKE_LOADING", gate.to_str().unwrap())], &[]);
    server.until_ready().await;
    std::fs::write(&gate, "").unwrap();
    let (status, answer) = server.ask(user("die")).await;
    assert_eq!((status, &answer["error"]["type"]), (StatusCode::BAD_GATEWAY, &json!("server_error")));
    // Whoever heard of it is told to wait from the very next request on.
    assert_come_back(server.chat(&user("hi")).send().await.unwrap()).await;
    until(async || server.count("START") == 2).await;
    assert_eq!(server.get("/health").await.status(), StatusCode::SERVICE_UNAVAILABLE);
    std::fs::remove_file(&gate).unwrap();
    server.until_ready().await;
    assert_eq!(server.ask(user("hi")).await.0, StatusCode::OK);

    let response = server.chat(&with("die", "stream", json!(true))).send().await.unwrap();
    let events = events(response).await;
    let last: Value = serde_json::from_str(events.last().unwrap()).unwrap();
    assert_eq!(last["error"]["type"], "server_error", "{events:?}");
}

#[tokio::test]
async fn a_schema_reaches_the_engine_in_its_own_order() {
    let server = Server::ready("schema", &[]).await;
    let schema = json!({"type": "object", "properties": {"z y": {"type": "string"}, "a": {"type": "string"}}});
    let format = json!({"type": "json_schema", "json_schema": {"name": "x", "strict": true, "schema": schema}});
    assert_eq!(server.ask(with("hi", "response_format", format)).await.0, StatusCode::OK);
    let line = server.sent().pop().unwrap();
    let word = line.split(' ').find_map(|word| word.strip_prefix("grammar=")).unwrap();
    assert!(word.find("z\\u0020y").unwrap() < word.find("\"a\"").unwrap(), "{word}");
    assert_eq!(
        serde_json::from_str::<Value>(word).unwrap(),
        json!({"kind": "json_schema", "schema": schema, "think": false})
    );
}

/// A PNG as far as its first eight bytes say, and `rest` after them.
fn picture(rest: &str) -> Value {
    let bytes = [&b"\x89PNG\r\n\x1a\n"[..], rest.as_bytes()].concat();
    json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", BASE64_STANDARD.encode(bytes))}})
}

#[tokio::test]
async fn pictures_stand_where_the_message_has_them() {
    let server = Server::ready("pictures", &[]).await;
    let text = |text: &str| json!({"type": "text", "text": text});
    let parts = json!([picture("ab"), text("Что <|image_pad|>"), picture("abc"), text("?")]);
    let (status, answer) = server.ask(json!({"messages": [{"role": "user", "content": parts}]})).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    // Each pad once for every row, the one that is text as it was, then the
    // file of the rows: the first picture's, the second's.
    assert_eq!(
        answer["choices"][0]["message"]["content"],
        "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>Что <|image_pad|>\
         <|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>?2,3,"
    );
    let line = server.sent().into_iter().find(|line| line.starts_with("ENC ")).unwrap();
    let dir = Path::new(line.split(' ').nth(1).unwrap()).parent().unwrap().to_owned();
    until(async || !dir.exists()).await;

    for role in ["system", "assistant"] {
        let (status, answer) = server.ask(json!({"messages": [{"role": role, "content": [picture("ab")]}]})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{role}");
        assert_eq!(answer["error"]["message"], "messages: only a user's message may hold a picture");
    }

    let broken = json!({"messages": [{"role": "user", "content": [picture("broken")]}]});
    let (status, answer) = server.ask(broken).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(answer["error"]["message"], "a picture could not be read: cannot read the image");
    assert_eq!(server.ask(user("next")).await.0, StatusCode::OK);
    assert_eq!(server.count("START"), 1);
}

#[tokio::test]
async fn an_unloaded_model_is_gone_until_it_is_asked_for() {
    let server = Server::ready("unload", &[]).await;
    for _ in 0..2 {
        assert_eq!(server.order("/v1/unload", json!({})).await, (StatusCode::OK, json!({"status": "unloaded"})));
    }
    assert_eq!(server.sent().last().map(String::as_str), Some("QUIT"));
    assert_eq!(server.status().await["status"], "unloaded");
    assert_eq!(server.get("/health").await.status(), StatusCode::OK);
    // By a request, and by an order.
    let (status, answer) = server.ask(user("hi")).await;
    assert_eq!((status, &answer["choices"][0]["message"]["content"]), (StatusCode::OK, &json!("hi")));
    assert_eq!(server.count("START"), 2);
    server.order("/v1/unload", json!({})).await;
    for _ in 0..2 {
        assert_eq!(server.order("/v1/load", json!({})).await.0, StatusCode::OK);
    }
    assert_eq!(server.count("START"), 3);
    assert_eq!(server.status().await["status"], "loaded");
}

#[tokio::test]
async fn a_load_under_way_is_given_up_for_an_unload() {
    let gate = std::env::temp_dir().join(format!("basalt-http-unload-gate-{}", std::process::id()));
    std::fs::write(&gate, "").unwrap();
    let server = Server::start("unloading", &["--unloaded"], &[("FAKE_LOADING", gate.to_str().unwrap())], &[]);
    until(async || server.status().await["status"] == "unloaded").await;
    assert_eq!(server.count("START"), 0);
    let (load, unload) = tokio::join!(server.order("/v1/load", json!({})), async {
        until(async || server.count("START") == 1).await;
        server.order("/v1/unload", json!({})).await
    });
    assert_eq!(load.0, StatusCode::SERVICE_UNAVAILABLE, "{}", load.1);
    assert_eq!(unload.0, StatusCode::OK);
    std::fs::remove_file(&gate).unwrap();
    assert_eq!(server.ask(user("hi")).await.0, StatusCode::OK);
    assert_eq!(server.count("START"), 2);
}

#[tokio::test]
async fn memory_is_lent_and_stays_lent_over_a_new_start() {
    let server = Server::ready("vram", &[]).await;
    assert_eq!(server.status().await["vram"], Value::Null);
    let lent = json!({"reserve_mib": 2500, "vram_free_mib": 2200});
    let (status, answer) = server.order("/v1/vram", json!({"reserve_mib": 2500})).await;
    assert_eq!((status, &answer["vram"]), (StatusCode::OK, &lent));
    // A refusal says why and changes nothing.
    let (status, answer) = server.order("/v1/vram", json!({"reserve_mib": 4500})).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(answer["error"]["message"], "1025 MiB of RAM needed, 472 free (nothing changed)");
    assert_eq!(server.status().await["vram"], lent);
    // Whoever borrowed it has it still when the engine comes back.
    assert_eq!(server.ask(user("die")).await.0, StatusCode::BAD_GATEWAY);
    until(async || server.status().await["vram"] == lent).await;
    assert_eq!(server.count("VRAM 2500"), 2);
    // With no engine there the figure is kept for the next one.
    server.order("/v1/unload", json!({})).await;
    let kept = server.order("/v1/vram", json!({"reserve_mib": 3000})).await;
    assert_eq!(kept, (StatusCode::OK, json!({"status": "kept", "reserve_mib": 3000})));
    let (_, loaded) = server.order("/v1/load", json!({})).await;
    assert_eq!(loaded["vram"]["reserve_mib"], 3000);
    let (_, back) = server.order("/v1/vram", json!({"reserve_mib": null})).await;
    assert_eq!(back["vram"]["reserve_mib"], 544);
}

#[tokio::test]
async fn a_load_that_fails_is_told_and_the_server_stays() {
    let server = Server::start("fails", &["--unloaded"], &[("FAKE_BROKEN", "1")], &[]);
    let (status, answer) = server.order("/v1/load", json!({})).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert!(answer["error"]["message"].as_str().unwrap().contains("did not start"), "{answer}");
    assert_eq!(server.ask(user("hi")).await.0, StatusCode::BAD_GATEWAY);
    until(async || server.status().await["status"] == "unloaded").await;
    assert!(server.status().await["error"].as_str().unwrap().contains("did not start"));
}

/// `curl -X POST` with no body: an order all the same. A page in a browser
/// names its origin, and then the body must be `{}` as JSON.
#[tokio::test]
async fn an_order_with_no_body_is_taken_from_a_client_that_is_no_page() {
    let server = Server::ready("bare", &[]).await;
    let post = |path: &str| server.client.post(format!("{}{path}", server.base));
    let page = post("/v1/unload").header("Origin", "https://example.com").send().await.unwrap();
    assert_eq!(page.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(server.status().await["status"], "loaded");
    let bare = post("/v1/unload").send().await.unwrap();
    assert_eq!(bare.status(), StatusCode::OK);
    assert_eq!(bare.json::<Value>().await.unwrap(), json!({"status": "unloaded"}));
    assert_eq!(server.order("/v1/load", json!({})).await.0, StatusCode::OK);
    assert_eq!(server.order("/v1/unload", json!({"x": 1})).await.0, StatusCode::BAD_REQUEST);
    assert_eq!(server.status().await["status"], "loaded");
    assert_eq!(
        post("/v1/load").header("Content-Type", "application/json").send().await.unwrap().status(),
        StatusCode::OK
    );
    // Lending memory still needs its words.
    assert_eq!(post("/v1/vram").send().await.unwrap().status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

/// `access add` makes a token for each person; a user asks, an admin also
/// loads and unloads; Bearer or Basic; taking someone off needs no restart.
#[tokio::test]
async fn an_access_list_lets_people_in_as_their_role_allows() {
    let dir = scratch("access-list");
    let file = dir.join("access.json");
    let access = |words: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_basalt-http"))
            .arg("access")
            .args(words)
            .arg("--file")
            .arg(&file)
            .env_remove("BASALT_HTTP_CONFIG")
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let token = |printed: String| printed.lines().last().unwrap().rsplit(' ').next().unwrap().to_owned();
    let anna = token(access(&["add", "anna"]));
    let boris = token(access(&["add", "boris", "--admin"]));
    assert_eq!(access(&["list"]), "anna\tuser\nboris\tadmin\n");

    let options = ["--access", file.to_str().unwrap(), "--allow", "10.0.0.0/8,fd00::/8"];
    let server = Server::start("access", &options, &[], &[("BASALT_HTTP_API_KEY", "key")]);
    server.until_ready().await;
    let url = |path: &str| format!("{}{path}", server.base);
    let status = |response: Response| response.status();

    let refused = server.get("/v1/models").await;
    assert_eq!(refused.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(refused.headers()["www-authenticate"], "Bearer, Basic realm=\"mnemovi-companion\"");
    let models = server.client.get(url("/v1/models")).bearer_auth(&anna).send().await.unwrap();
    assert_eq!(status(models), StatusCode::OK);
    let basic = server.client.get(url("/v1/status")).basic_auth("anna", Some(&anna)).send().await.unwrap();
    assert_eq!(status(basic), StatusCode::OK);
    let wrong_name = server.client.get(url("/v1/status")).basic_auth("boris", Some(&anna)).send().await.unwrap();
    assert_eq!(status(wrong_name), StatusCode::UNAUTHORIZED);

    let unload = |token: &str| server.client.post(url("/v1/unload")).bearer_auth(token).json(&json!({})).send();
    let forbidden = unload(&anna).await.unwrap();
    assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
    let error: Value = forbidden.json().await.unwrap();
    assert_eq!(error["error"]["code"], "permission_denied", "{error}");
    assert_eq!(status(unload(&boris).await.unwrap()), StatusCode::OK);
    let load = server.client.post(url("/v1/load")).bearer_auth("key").json(&json!({})).send().await.unwrap();
    assert_eq!(status(load), StatusCode::OK);

    access(&["remove", "anna"]);
    let gone = server.client.get(url("/v1/models")).bearer_auth(&anna).send().await.unwrap();
    assert_eq!(status(gone), StatusCode::UNAUTHORIZED);
    let kept = server.client.get(url("/v1/models")).bearer_auth(&boris).send().await.unwrap();
    assert_eq!(status(kept), StatusCode::OK);
}

/// Which computer this is: a hash of its id, never the id, its name and its
/// addresses but loopback.
#[tokio::test]
async fn the_status_names_the_machine() {
    let server = Server::ready("machine", &[]).await;
    let machine = &server.status().await["machine"];
    assert!(machine["name"].is_string(), "{machine}");
    let addresses = machine["addresses"].as_array().unwrap();
    assert!(addresses.iter().all(|ip| ip != "127.0.0.1" && ip != "::1"), "{machine}");
    if let Some(id) = machine.get("id") {
        let id = id.as_str().unwrap();
        assert!(id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{id}");
    }
}

/// What a page in a browser could send here unasked.
#[tokio::test]
async fn an_order_that_is_not_json_is_refused() {
    let server = Server::ready("orders", &[]).await;
    for path in ["/v1/load", "/v1/unload", "/v1/vram"] {
        let plain = server.client.post(format!("{}{path}", server.base)).body("{}").send().await.unwrap();
        assert_eq!(plain.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE, "{path}");
        assert_eq!(server.order(path, json!({"typo": 1})).await.0, StatusCode::BAD_REQUEST, "{path}");
    }
    assert_eq!(server.status().await["status"], "loaded");
}

#[tokio::test]
async fn a_key_is_asked_for_everywhere_but_health() {
    let server = Server::start("key", &[], &[], &[("BASALT_HTTP_API_KEY", "right")]);
    server.until_ready().await;
    assert_eq!(server.get("/v1/models").await.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(server.ask(user("hi")).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(server.order("/v1/unload", json!({})).await.0, StatusCode::UNAUTHORIZED);
    let wrong = server.chat(&user("hi")).bearer_auth("wrong").send().await.unwrap();
    assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);
    let right = server.chat(&user("hi")).bearer_auth("right").send().await.unwrap();
    assert_eq!(right.status(), StatusCode::OK);
}

#[cfg(unix)]
#[tokio::test]
async fn sigterm_ends_a_running_answer_the_engine_and_the_server() {
    let mut server = Server::ready("sigterm", &[]).await;
    let running = tokio::spawn(server.chat(&user("forever")).send());
    until(async || server.count("GENT") == 1).await;
    let pid = server.child.id().to_string();
    assert!(Command::new("kill").args(["-TERM", &pid]).status().unwrap().success());
    assert_eq!(running.await.unwrap().unwrap().status(), StatusCode::BAD_GATEWAY);
    let mut status = None;
    until(async || {
        status = server.child.try_wait().unwrap();
        status.is_some()
    })
    .await;
    assert_eq!(status.unwrap().code(), Some(0));
    assert_eq!(server.sent().last().map(String::as_str), Some("QUIT"));
}

#[tokio::test]
async fn a_closed_standard_input_ends_the_engine_and_the_server_if_asked_to() {
    for (name, options, ends) in [("stdin-held", &["--until-stdin-closes"][..], true), ("stdin-free", &[], false)] {
        let mut server = Server::ready(name, options).await;
        server.child.stdin.take(); // closes it
        if ends {
            until(async || server.child.try_wait().unwrap().is_some()).await;
            assert!(server.child.wait().unwrap().success());
            assert_eq!(server.sent().last().map(String::as_str), Some("QUIT"));
        } else {
            assert_eq!(server.ask(user("hello")).await.0, StatusCode::OK);
            assert!(server.child.try_wait().unwrap().is_none());
        }
    }
}

#[test]
fn a_start_that_cannot_work_is_refused_at_once() {
    let refused = |name: &str, options: &[&str], engine_env: &[(&str, &str)]| {
        let dir = scratch(name);
        let mut server = command(&dir, options, engine_env).spawn().unwrap();
        let started = std::time::Instant::now();
        let status = loop {
            let status = server.try_wait().unwrap();
            if status.is_some() || started.elapsed() > PATIENCE {
                break status;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let _ = server.kill();
        let output = server.wait_with_output().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(status.is_some_and(|status| !status.success()), "it did not refuse: {status:?}");
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let open = refused("open", &["--bind", "0.0.0.0:0"], &[]);
    assert!(open.contains("BASALT_HTTP_API_KEY"), "{open}");
    let broken = refused("broken", &[], &[("FAKE_BROKEN", "1")]);
    assert!(broken.contains("did not start"), "{broken}");
}

/// The program that started it has crashed: nobody reads its log any more.
#[tokio::test]
async fn a_server_whose_log_nobody_reads_still_ends() {
    let dir = scratch("log-unread");
    let mut child = command(&dir, &["--until-stdin-closes"], &[]).spawn().unwrap();
    let mut log = BufReader::new(child.stderr.take().unwrap());
    let mut server = Server { child, base: String::new(), dir, client: Client::new() };
    let mut line = String::new();
    while !line.contains("listening on ") {
        line.clear();
        assert_ne!(log.read_line(&mut line).unwrap(), 0, "the server ended before it listened");
    }
    drop(log);
    drop(server.child.stdin.take());
    until(async || server.child.try_wait().unwrap().is_some()).await;
}
