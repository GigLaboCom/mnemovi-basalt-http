//! The routes: `/health`, `/v1/models`, `/v1/chat/completions`, and those
//! that share the card with other programs: `/v1/status`, `/v1/load`,
//! `/v1/unload`, `/v1/vram`.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body as HttpBody;
use axum::extract::rejection::JsonRejection;
use axum::extract::{ConnectInfo, DefaultBodyLimit, FromRequest, Request as HttpRequest, State as Shared};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde_json::{json, Value};
use tokio::time::timeout;
use tracing::Instrument;

use crate::access::{Denied, Guard, ADMIN_PATHS};
use crate::engine::{Done, Event, Failure, Finish, Handle, Running, State};
use crate::machine::Machine;
use crate::model::{Detokenizer, Model};
use crate::openai::{usage, ApiError, ChatRequest};
use crate::stop::StopWatch;
use crate::update::{Asking, Program, Watch};

/// When a client is told to come back while the engine loads or is busy.
const RETRY_AFTER_S: u64 = 10;
/// The largest request: a long text, or a few pictures.
const BODY_BYTES: usize = 64 << 20;

pub struct Server {
    pub program: Program,
    pub engine: Handle,
    pub model: Model,
    /// An answer can be held to a JSON schema.
    pub grammar: bool,
    /// What the model is called in an answer.
    pub name: String,
    /// Who may ask, and from where.
    pub guard: Guard,
    /// How long a request may wait for the ones before it.
    pub queue_wait: Duration,
    pub requests: AtomicU64,
    /// The computer it runs on, for an app to tell it from another one.
    pub machine: Machine,
    /// A newer version, and what its install waits for.
    pub update: Arc<Watch>,
}

pub fn router(server: Arc<Server>) -> Router {
    let api = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/status", get(status))
        .route("/v1/load", post(load))
        .route("/v1/unload", post(unload))
        .route("/v1/vram", post(vram))
        .layer(DefaultBodyLimit::max(BODY_BYTES))
        .route_layer(middleware::from_fn_with_state(server.clone(), authorize));
    Router::new()
        .route("/health", get(health))
        .merge(api)
        .layer(middleware::from_fn_with_state(server.clone(), source))
        .with_state(server)
}

/// Only from the addresses let in, if any are named: before anything else,
/// `/health` too. The address is the connection's own, never a header's.
async fn source(Shared(server): Shared<Arc<Server>>, request: HttpRequest, next: Next) -> Response {
    let peer = request.extensions().get::<ConnectInfo<SocketAddr>>().map(|ConnectInfo(peer)| peer.ip());
    if server.guard.source(peer) {
        return next.run(request).await;
    }
    tracing::warn!(peer = ?peer, "refused: the address is not on the allow list");
    ApiError::forbidden("requests from this address are not taken").into_response()
}

/// Who asks, and whether they may: what is logged of the request names them.
async fn authorize(Shared(server): Shared<Arc<Server>>, request: HttpRequest, next: Next) -> Response {
    let given = request.headers().get(header::AUTHORIZATION).and_then(|value| value.to_str().ok());
    let path = request.uri().path().to_owned();
    match server.guard.check(given, &path) {
        Ok(who) => {
            let span = tracing::info_span!("request", %who);
            if ADMIN_PATHS.contains(&path.as_str()) {
                // The card is everyone's: who loaded, unloaded or lent it is told.
                span.in_scope(|| tracing::info!("{path}"));
            }
            next.run(request).instrument(span).await
        }
        Err(Denied::Role) => ApiError::forbidden("this order is for an administrator").into_response(),
        Err(Denied::Credentials) => {
            let mut response = ApiError::unauthorized().into_response();
            let challenge = HeaderValue::from_static("Bearer, Basic realm=\"mnemovi-companion\"");
            response.headers_mut().insert(header::WWW_AUTHENTICATE, challenge);
            response
        }
    }
}

/// 200 where a request would be taken: loaded, or loaded by the request.
async fn health(Shared(server): Shared<Arc<Server>>) -> Response {
    let state = server.engine.state.borrow().clone();
    let status = match state {
        State::Ready { context, .. } => {
            return Json(json!({"status": "ok", "model": server.name, "context": context})).into_response()
        }
        State::Unloaded { .. } => return Json(json!({"status": "unloaded", "model": server.name})).into_response(),
        State::Loading => "loading",
        State::Unloading => "unloading",
    };
    (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status": status}))).into_response()
}

async fn status(Shared(server): Shared<Arc<Server>>) -> Json<Value> {
    let state = server.engine.state.borrow().clone();
    let mut status = json!({
        "version": server.program.version,
        "model": server.name,
        "vision": server.model.vision,
        "machine": server.machine.json(),
    });
    if let Some(update) = server.update.json() {
        status["update"] = update;
    }
    match state {
        State::Ready { context, memory } => {
            status["status"] = json!("loaded");
            status["context"] = json!(context);
            status["vram"] = json!(memory);
        }
        State::Unloaded { error } => {
            status["status"] = json!("unloaded");
            status["error"] = json!(error);
        }
        State::Loading => status["status"] = json!("loading"),
        State::Unloading => status["status"] = json!("unloading"),
    }
    Json(status)
}

/// An order without words: `{}`, as JSON. A page in a browser cannot send
/// that type to this address without being let.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Nothing {}

/// `{}`, or no body at all from a client that is no page: a browser names the
/// page's origin in every `POST`, and with an empty body could otherwise send
/// the order from any site unasked. `curl -X POST` names none.
struct Order;

/// The most an order's body is read of.
const ORDER_BYTES: usize = 64 << 10;

impl<S: Send + Sync> FromRequest<S> for Order {
    type Rejection = ApiError;

    async fn from_request(request: HttpRequest, state: &S) -> Result<Order, ApiError> {
        let (parts, body) = request.into_parts();
        let bytes = axum::body::to_bytes(body, ORDER_BYTES)
            .await
            .map_err(|error| ApiError::invalid(format!("the body could not be read: {error}")))?;
        if bytes.is_empty() && !parts.headers.contains_key(header::ORIGIN) {
            return Ok(Order);
        }
        let request = HttpRequest::from_parts(parts, HttpBody::from(bytes));
        let Json(Nothing {}) =
            Json::from_request(request, state).await.map_err(|rejection| ApiError::unread(&rejection))?;
        Ok(Order)
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Reserve {
    /// `null`: what the engine was started with.
    reserve_mib: Option<u64>,
}

type Body<T> = Result<Json<T>, JsonRejection>;

fn read<T>(body: Body<T>) -> Result<T, ApiError> {
    body.map(|Json(body)| body).map_err(|rejection| ApiError::unread(&rejection))
}

async fn load(Shared(server): Shared<Arc<Server>>, _: Order) -> Result<Json<Value>, ApiError> {
    let _asking = server.update.ask();
    let memory = server.engine.load().await.map_err(ApiError::refused)?;
    Ok(Json(json!({"status": "loaded", "vram": memory})))
}

async fn unload(Shared(server): Shared<Arc<Server>>, _: Order) -> Result<Json<Value>, ApiError> {
    let _asking = server.update.ask();
    server.engine.unload().await.map_err(ApiError::refused)?;
    Ok(Json(json!({"status": "unloaded"})))
}

async fn vram(Shared(server): Shared<Arc<Server>>, body: Body<Reserve>) -> Result<Json<Value>, ApiError> {
    let _asking = server.update.ask();
    let mib = read(body)?.reserve_mib;
    Ok(Json(match server.engine.reserve(mib).await.map_err(ApiError::refused)? {
        Some(memory) => json!({"status": "ok", "vram": memory}),
        // No engine to tell it: the next load starts with it.
        None => json!({"status": "kept", "reserve_mib": mib}),
    }))
}

async fn models(Shared(server): Shared<Arc<Server>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{"id": server.name, "object": "model", "created": 0, "owned_by": server.program.name}],
    }))
}

async fn chat(Shared(server): Shared<Arc<Server>>, body: Body<ChatRequest>) -> Result<Response, ApiError> {
    let asking = server.update.ask();
    let body = read(body)?;
    let stream = body.stream.unwrap_or(false);
    let asked = body.check(&server.model, server.grammar)?;
    // A model that is not there is loaded for the request that asks for it.
    let absent = match &*server.engine.state.borrow() {
        State::Loading => Some("the model is loading"),
        State::Unloading => Some("the model is being unloaded"),
        State::Ready { .. } | State::Unloaded { .. } => None,
    };
    if let Some(why) = absent {
        return Err(ApiError::busy(why, RETRY_AFTER_S));
    }
    let mut running = server
        .engine
        .submit(asked.request)
        .ok_or_else(|| ApiError::busy("too many requests are waiting", RETRY_AFTER_S))?;
    // Nothing is answered before the engine has taken the request, so that a
    // prompt too long or a schema refused is a status, not a broken stream.
    let first = timeout(server.queue_wait, running.events.recv())
        .await
        .map_err(|_| ApiError::busy("the requests before this one took too long", RETRY_AFTER_S))?;
    match first {
        Some(Event::Failed(failure)) => return Err(ApiError::failed(failure)),
        Some(_) => {}
        None => return Err(ApiError::busy("the engine is being started again", RETRY_AFTER_S)),
    }
    let reply = Reply {
        running,
        text: Detokenizer::default(),
        watch: StopWatch::new(asked.stop),
        met: false,
        last: None,
        server: server.clone(),
        span: tracing::Span::current(),
        _asking: asking,
    };
    let number = server.requests.fetch_add(1, Ordering::Relaxed);
    let head = Head {
        id: format!("chatcmpl-{}-{number}", std::process::id()),
        created: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |now| now.as_secs()),
        model: server.name.clone(),
    };
    if stream {
        Ok(streamed(reply, head, asked.include_usage))
    } else {
        whole(reply, &head).await
    }
}

struct Head {
    id: String,
    created: u64,
    model: String,
}

impl Head {
    fn object(&self, object: &str, choices: Value, usage: Option<Value>) -> Value {
        let mut value = json!({
            "id": self.id,
            "object": object,
            "created": self.created,
            "model": self.model,
            "choices": choices,
        });
        if let Some(usage) = usage {
            value["usage"] = usage;
        }
        value
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        let choices = json!([{"index": 0, "delta": delta, "finish_reason": finish}]);
        self.object("chat.completion.chunk", choices, None)
    }
}

async fn whole(mut reply: Reply, head: &Head) -> Result<Response, ApiError> {
    let mut text = String::new();
    loop {
        match reply.next().await {
            Piece::Text(piece) => text.push_str(&piece),
            Piece::End { finish, done } => {
                let choices = json!([{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                }]);
                return Ok(Json(head.object("chat.completion", choices, Some(usage(&done)))).into_response());
            }
            Piece::Failed(failure) => return Err(ApiError::failed(failure)),
        }
    }
}

fn streamed(reply: Reply, head: Head, include_usage: bool) -> Response {
    let opening = head.chunk(json!({"role": "assistant", "content": ""}), None).to_string();
    let first = stream::iter([opening]);
    let rest = stream::unfold(Some((reply, head)), move |state| async move {
        let (mut reply, head) = state?;
        Some(match reply.next().await {
            Piece::Text(text) => {
                let chunk = head.chunk(json!({"content": text}), None).to_string();
                (vec![chunk], Some((reply, head)))
            }
            Piece::End { finish, done } => {
                let mut chunks = vec![head.chunk(json!({}), Some(finish)).to_string()];
                if include_usage {
                    chunks.push(head.object("chat.completion.chunk", json!([]), Some(usage(&done))).to_string());
                }
                chunks.push("[DONE]".to_owned());
                (chunks, None)
            }
            // The status has gone out: the error is the stream's last event,
            // and there is no [DONE] after it.
            Piece::Failed(failure) => (vec![ApiError::failed(failure).body().to_string()], None),
        })
    });
    let events = stream::StreamExt::chain(first, stream::StreamExt::flat_map(rest, stream::iter));
    let events = stream::StreamExt::map(events, |data| Ok::<_, Infallible>(SseEvent::default().data(data)));
    Sse::new(events).keep_alive(KeepAlive::default()).into_response()
}

enum Piece {
    Text(String),
    End { finish: &'static str, done: Done },
    Failed(Failure),
}

/// An answer as it comes: tokens to text, held to the stop sequences. Dropped
/// before its end, it stops the engine.
struct Reply {
    running: Running,
    text: Detokenizer,
    watch: StopWatch,
    /// A stop sequence was met: what still comes is not the answer's.
    met: bool,
    /// The end, once it is known and the last text has gone out before it.
    last: Option<Done>,
    server: Arc<Server>,
    /// The request's: a streamed answer ends after its handler has.
    span: tracing::Span,
    /// No update restarts the server before the answer's end.
    _asking: Asking,
}

impl Reply {
    async fn next(&mut self) -> Piece {
        loop {
            if let Some(done) = self.last.take() {
                return self.end(done);
            }
            let text = match self.running.events.recv().await {
                Some(Event::Accepted) => continue,
                Some(Event::Token(_)) if self.met => continue,
                Some(Event::Token(id)) => {
                    let text = self.text.push(self.server.model.vocabulary.bytes(id));
                    self.watched(&text)
                }
                Some(Event::Done(done)) => {
                    self.last = Some(done);
                    if self.met {
                        continue;
                    }
                    let rest = self.text.finish();
                    let text = self.watched(rest);
                    if self.met {
                        text
                    } else {
                        text + &self.watch.finish()
                    }
                }
                Some(Event::Failed(failure)) => return Piece::Failed(failure),
                None => return Piece::Failed(Failure::Engine("the engine ended during the request".to_owned())),
            };
            if !text.is_empty() {
                return Piece::Text(text);
            }
        }
    }

    fn watched(&mut self, text: &str) -> String {
        let (text, met) = self.watch.push(text);
        if met {
            self.met = true;
            self.running.stop.cancel();
        }
        text
    }

    fn end(&self, done: Done) -> Piece {
        let finish = match done.finish {
            Finish::Length if !self.met => "length",
            _ => "stop",
        };
        let _request = self.span.enter();
        tracing::info!(
            prompt = done.prompt,
            reused = done.reused,
            generated = done.generated,
            prompt_ms = done.prompt_ms,
            decode_ms = done.decode_ms,
            finish,
            "answered"
        );
        Piece::End { finish, done }
    }
}
