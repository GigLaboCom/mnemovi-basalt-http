//! The OpenAI wire: what a `chat/completions` request may say, checked and
//! turned into the engine's, and the shapes that go back.
//!
//! A field that would change the answer and is not served here is refused by
//! name, never read past: a client that asked for tools and silently got prose
//! has no way to tell.

use axum::extract::rejection::JsonRejection;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::prelude::{Engine as _, BASE64_STANDARD};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::chat::{self, Message, Part, Prompt, Role, PICTURE_PAD};
use crate::engine::{Done, Failure, Input, Request, Sampling};
use crate::model::Model;

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    messages: Vec<WireMessage>,
    #[serde(default)]
    pub stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<u32>,
    min_p: Option<f64>,
    frequency_penalty: Option<f64>,
    presence_penalty: Option<f64>,
    seed: Option<i64>,
    stop: Option<Stop>,
    n: Option<u32>,
    response_format: Option<Value>,
    reasoning_effort: Option<String>,
    chat_template_kwargs: Option<TemplateArguments>,
    tools: Option<Vec<Value>>,
    logprobs: Option<bool>,
    logit_bias: Option<serde_json::Map<String, Value>>,
}

#[derive(Debug, Deserialize)]
struct WireMessage {
    role: String,
    content: Option<Content>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<WirePart>),
}

#[derive(Debug, Deserialize)]
struct WirePart {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    image_url: Option<ImageUrl>,
}

#[derive(Debug, Deserialize)]
struct ImageUrl {
    url: String,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct TemplateArguments {
    enable_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

/// A request checked: what the engine is asked, and what is the server's to do.
pub struct Asked {
    pub request: Request,
    pub stop: Vec<String>,
    pub include_usage: bool,
}

impl ChatRequest {
    /// # Errors
    /// A field out of range, or one this server does not serve.
    pub fn check(self, model: &Model, grammar_on: bool) -> Result<Asked, ApiError> {
        let defaults = model.sampling;
        let refuse = |field: &'static str, why: &str| Err(ApiError::field(field, why));
        if self.tools.is_some_and(|tools| !tools.is_empty()) {
            return refuse("tools", "tools are not served here");
        }
        if self.n.is_some_and(|n| n != 1) {
            return refuse("n", "one answer per request");
        }
        if self.logprobs == Some(true) {
            return refuse("logprobs", "log probabilities are not served here");
        }
        if self.logit_bias.is_some_and(|bias| !bias.is_empty()) {
            return refuse("logit_bias", "logit bias is not served here");
        }
        if self.chat_template_kwargs.and_then(|given| given.enable_thinking) == Some(true) {
            return refuse("chat_template_kwargs", "thinking is always off here");
        }
        if self.reasoning_effort.is_some_and(|effort| !matches!(effort.as_str(), "none" | "off")) {
            return refuse("reasoning_effort", "thinking is always off here: send \"none\" or leave it out");
        }
        let within = |field: &'static str, value: Option<f64>, low: f64, high: f64| match value {
            Some(value) if !(low..=high).contains(&value) => {
                Err(ApiError::field(field, &format!("must be between {low} and {high}")))
            }
            value => Ok(value),
        };
        let sampling = Sampling {
            temperature: within("temperature", self.temperature, 0.0, 2.0)?.or(defaults.temperature).unwrap_or(1.0),
            top_p: within("top_p", self.top_p, 0.0, 1.0)?.or(defaults.top_p),
            top_k: self.top_k.or(defaults.top_k),
            min_p: within("min_p", self.min_p, 0.0, 1.0)?.or(defaults.min_p),
            frequency_penalty: within("frequency_penalty", self.frequency_penalty, -2.0, 2.0)?.unwrap_or(0.0),
            presence_penalty: within("presence_penalty", self.presence_penalty, -2.0, 2.0)?.unwrap_or(0.0),
            seed: self.seed,
        };
        let max_new = match self.max_completion_tokens.or(self.max_tokens) {
            Some(0) => return refuse("max_tokens", "must be at least 1"),
            Some(max) => max.min(u64::from(u32::MAX)),
            // As far as the context goes: the engine cuts the cap to the room.
            None => u64::from(u32::MAX),
        };
        let stop = match self.stop {
            None => Vec::new(),
            Some(Stop::One(one)) => vec![one],
            Some(Stop::Many(many)) => many,
        };
        if stop.iter().any(String::is_empty) {
            return refuse("stop", "an empty stop sequence");
        }
        let grammar = grammar(self.response_format.as_ref())?;
        if grammar.is_some() && !grammar_on {
            return refuse("response_format", "the engine was started without `--grammar on`");
        }
        if self.messages.is_empty() {
            return refuse("messages", "must not be empty");
        }
        let mut pictures = Vec::new();
        let messages =
            self.messages.into_iter().map(|message| message.read(&mut pictures)).collect::<Result<Vec<_>, _>>()?;
        Ok(Asked {
            request: Request { input: input(chat::qwen4(&messages), pictures, model)?, max_new, sampling, grammar },
            stop,
            include_usage: self.stream_options.and_then(|options| options.include_usage).unwrap_or(false),
        })
    }
}

fn input(prompt: Prompt, pictures: Vec<Vec<u8>>, model: &Model) -> Result<Input, ApiError> {
    if !pictures.is_empty() && !model.vision {
        return Err(ApiError::field("messages", "the engine as it was started reads no pictures"));
    }
    let tokenizer = match &model.tokenizer {
        Some(tokenizer) if !pictures.is_empty() || !model.text => tokenizer,
        _ => return Ok(Input::Text(prompt)),
    };
    let pad = tokenizer.marker(PICTURE_PAD);
    let ids = tokenizer.encode(&prompt);
    // Only the markup makes this token: a message that spells it is text.
    let pads: Vec<usize> = (0..ids.len()).filter(|at| Some(ids[*at]) == pad).collect();
    if pads.len() != pictures.len() {
        return Err(ApiError::field("messages", "the model has no place for a picture"));
    }
    Ok(Input::Ids { ids, pads, pictures })
}

impl WireMessage {
    /// The message, its pictures put behind those of the messages before it.
    fn read(self, pictures: &mut Vec<Vec<u8>>) -> Result<Message, ApiError> {
        let role = match self.role.as_str() {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            other => return Err(ApiError::field("messages", &format!("the role {other:?} is not served here"))),
        };
        let parts = match self.content {
            None => Vec::new(),
            Some(Content::Text(text)) => vec![Part::Text(text)],
            Some(Content::Parts(parts)) => parts
                .into_iter()
                .map(|part| match part {
                    WirePart { kind, text: Some(text), .. } if kind == "text" => Ok(Part::Text(text)),
                    WirePart { kind, image_url: Some(image), .. } if kind == "image_url" => {
                        if role != Role::User {
                            return Err(ApiError::field("messages", "only a user's message may hold a picture"));
                        }
                        pictures.push(picture(&image.url).map_err(|why| ApiError::field("messages", why))?);
                        Ok(Part::Picture)
                    }
                    WirePart { kind, .. } => Err(ApiError::field(
                        "messages",
                        &format!("a content part of type {kind:?} is not served here, only text and image_url"),
                    )),
                })
                .collect::<Result<_, _>>()?,
        };
        Ok(Message { role, parts })
    }
}

/// The bytes of a `data:` URL. Nothing is fetched and no file is opened: an
/// address in a request is somebody else's word.
fn picture(url: &str) -> Result<Vec<u8>, &'static str> {
    let data = url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
        .filter(|(kind, _)| kind.ends_with(";base64"))
        .map(|(_, data)| data)
        .ok_or("image_url: only a data: URL in base64 is read here, no address and no file")?;
    let bytes = BASE64_STANDARD.decode(data).map_err(|_| "image_url: the base64 does not read")?;
    // What the engine's own decoder reads.
    let known = [&b"\xff\xd8\xff"[..], b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"BM"];
    if !known.iter().any(|start| bytes.starts_with(start)) {
        return Err("image_url: not a JPEG, PNG, GIF or BMP picture");
    }
    Ok(bytes)
}

/// `response_format` as Basalt's `grammar` object. `think: false`: the answer
/// never opens a thinking block of its own.
fn grammar(format: Option<&Value>) -> Result<Option<Value>, ApiError> {
    let Some(format) = format.filter(|format| !format.is_null()) else {
        return Ok(None);
    };
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"kind": "json_object", "think": false}))),
        Some("json_schema") => match format.pointer("/json_schema/schema") {
            Some(schema @ Value::Object(_)) => {
                Ok(Some(json!({"kind": "json_schema", "schema": schema, "think": false})))
            }
            _ => Err(ApiError::field("response_format", "json_schema.schema is not an object")),
        },
        _ => Err(ApiError::field("response_format", "type is text, json_object or json_schema")),
    }
}

pub fn usage(done: &Done) -> Value {
    json!({
        "prompt_tokens": done.prompt,
        "completion_tokens": done.generated,
        "total_tokens": done.prompt + done.generated,
        "prompt_tokens_details": {"cached_tokens": done.reused},
    })
}

/// An error in OpenAI's shape.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    code: Option<&'static str>,
    param: Option<&'static str>,
    message: String,
    /// Seconds after which the same request is worth sending again.
    retry_after: Option<u64>,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: String) -> ApiError {
        ApiError { status, kind, code: None, param: None, message, retry_after: None }
    }

    pub fn invalid(message: String) -> ApiError {
        ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    /// A body that is not the JSON asked for, or is too large.
    pub fn unread(rejection: &JsonRejection) -> ApiError {
        let status = match rejection.status() {
            status @ (StatusCode::PAYLOAD_TOO_LARGE | StatusCode::UNSUPPORTED_MEDIA_TYPE) => status,
            _ => StatusCode::BAD_REQUEST,
        };
        ApiError::new(status, "invalid_request_error", rejection.body_text())
    }

    pub fn field(param: &'static str, why: &str) -> ApiError {
        ApiError { param: Some(param), ..ApiError::invalid(format!("{param}: {why}")) }
    }

    pub fn unauthorized() -> ApiError {
        ApiError {
            code: Some("invalid_api_key"),
            ..ApiError::new(StatusCode::UNAUTHORIZED, "invalid_request_error", "a wrong or missing API key".to_owned())
        }
    }

    /// Who asks is known, but may not do this, or not from where they are.
    pub fn forbidden(message: &str) -> ApiError {
        ApiError {
            code: Some("permission_denied"),
            ..ApiError::new(StatusCode::FORBIDDEN, "invalid_request_error", message.to_owned())
        }
    }

    /// Nothing is wrong with the request: 503, and when to come back. Never
    /// 429, which clients read as a quota of their own.
    pub fn busy(message: &str, retry_after: u64) -> ApiError {
        ApiError {
            retry_after: Some(retry_after),
            ..ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", message.to_owned())
        }
    }

    pub fn failed(failure: Failure) -> ApiError {
        match failure {
            Failure::TooLong(message) => ApiError {
                code: Some("context_length_exceeded"),
                param: Some("messages"),
                ..ApiError::invalid(message)
            },
            Failure::Refused(message) => ApiError::invalid(message),
            Failure::Engine(message) => ApiError::new(StatusCode::BAD_GATEWAY, "server_error", message),
            Failure::Unloaded => ApiError::busy("the model was unloaded", 1),
        }
    }

    /// An order the engine did not carry out. Its refusal is no fault of the
    /// request: the same one may pass when the machine has more room.
    pub fn refused(failure: Failure) -> ApiError {
        match failure {
            Failure::Refused(message) => ApiError::new(StatusCode::CONFLICT, "server_error", message),
            other => ApiError::failed(other),
        }
    }

    pub fn body(&self) -> Value {
        json!({"error": {
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": self.code,
        }})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (self.status, Json(self.body())).into_response();
        if let Some(seconds) = self.retry_after {
            response.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(seconds));
        }
        response
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{byte_alphabet, Files, SamplingDefaults, CONTROL, USER_DEFINED};

    fn check(body: Value) -> Result<Asked, ApiError> {
        let sampling = SamplingDefaults { temperature: Some(0.7), top_p: Some(0.8), top_k: Some(20), min_p: None };
        let files = Files { vocab: b"{}".into(), types: b"[]".into(), merges: Vec::new(), summary: b"{}".into() };
        let model = Model::new(&files, sampling, true, false).unwrap();
        serde_json::from_value::<ChatRequest>(body).unwrap().check(&model, true)
    }

    fn with(field: &str, value: Value) -> Value {
        let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
        body[field] = value;
        body
    }

    fn image(url: &str) -> Value {
        json!({"type": "image_url", "image_url": {"url": url, "detail": "auto"}})
    }

    #[test]
    fn a_picture_is_taken_from_the_request_itself_and_nowhere_else() {
        assert_eq!(picture("data:image/png;base64,iVBORw0KGgo=").unwrap(), b"\x89PNG\r\n\x1a\n");
        for url in [
            "http://127.0.0.1/a.png",
            "file:///etc/passwd",
            "/etc/passwd",
            "data:image/png,raw",
            "data:image/png;base64,не base64",
            "data:image/webp;base64,UklGRg==",
        ] {
            assert!(picture(url).is_err(), "{url}");
        }
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        for (field, value) in [
            ("tools", json!([{"type": "function"}])),
            ("n", json!(2)),
            ("logprobs", json!(true)),
            ("logit_bias", json!({"5": 1})),
            ("reasoning_effort", json!("high")),
            ("chat_template_kwargs", json!({"enable_thinking": true})),
            ("temperature", json!(3)),
            ("top_p", json!(-0.1)),
            ("max_tokens", json!(0)),
            ("stop", json!("")),
            ("response_format", json!({"type": "xml"})),
            ("response_format", json!({"type": "json_schema", "json_schema": {}})),
            ("messages", json!([])),
            ("messages", json!([{"role": "tool", "content": "4"}])),
            ("messages", json!([{"role": "user", "content": [{"type": "input_audio"}]}])),
            ("messages", json!([{"role": "system", "content": [image("data:image/png;base64,iVBORw0KGgo=")]}])),
            // Sound, and the engine under test reads no pictures.
            ("messages", json!([{"role": "user", "content": [image("data:image/png;base64,iVBORw0KGgo=")]}])),
        ] {
            let error = check(with(field, value.clone())).err().unwrap_or_else(|| panic!("{field} {value} was taken"));
            assert_eq!(error.param, Some(field), "{value}");
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn the_harmless_forms_of_those_fields_are_taken() {
        for (field, value) in [
            ("tools", json!([])),
            ("n", json!(1)),
            ("logprobs", json!(false)),
            ("reasoning_effort", json!("none")),
            ("chat_template_kwargs", json!({"enable_thinking": false})),
            ("response_format", json!({"type": "text"})),
            ("stop", Value::Null),
            ("cache_prompt", json!(true)),
        ] {
            assert!(check(with(field, value.clone())).is_ok(), "{field} {value}");
        }
    }

    #[test]
    fn a_request_overrides_the_models_own_sampling_field_by_field() {
        let sampling = check(with("temperature", json!(0.2))).ok().unwrap().request.sampling;
        assert_eq!((sampling.temperature, sampling.top_p, sampling.top_k), (0.2, Some(0.8), Some(20)));
        let sampling = check(with("top_k", json!(1))).ok().unwrap().request.sampling;
        assert_eq!((sampling.temperature, sampling.top_k), (0.7, Some(1)));
    }

    #[test]
    fn a_schema_keeps_the_order_its_client_wrote() {
        let schema = json!({"type": "object", "properties": {"z": {}, "a": {}, "m": {}}});
        let format = json!({"type": "json_schema", "json_schema": {"name": "x", "strict": true, "schema": schema}});
        let grammar = check(with("response_format", format)).ok().unwrap().request.grammar.unwrap();
        let text = grammar.to_string();
        let at = |name: &str| text.find(name).unwrap();
        assert!(at("\"z\"") < at("\"a\"") && at("\"a\"") < at("\"m\""), "{text}");
        assert_eq!(grammar["think"], json!(false));
    }

    /// An engine that reads pictures: a token for every byte, then Qwen4's
    /// markers from 256 on.
    fn seeing() -> Model {
        let mut vocab: serde_json::Map<String, Value> =
            byte_alphabet().into_iter().map(|(spelled, byte)| (spelled.to_string(), json!(byte))).collect();
        let mut types = vec![1; 256];
        let markers = [
            ("<|im_start|>", CONTROL),
            ("<|im_end|>", CONTROL),
            ("<think>", USER_DEFINED),
            ("</think>", USER_DEFINED),
            ("<|vision_start|>", CONTROL),
            (PICTURE_PAD, CONTROL),
            ("<|vision_end|>", CONTROL),
        ];
        for (marker, kind) in markers {
            vocab.insert(marker.to_owned(), json!(types.len()));
            types.push(kind);
        }
        let files = Files {
            vocab: Value::Object(vocab).to_string().into_bytes(),
            types: json!(types).to_string().into_bytes(),
            merges: Vec::new(),
            summary: br#"{"pre": "qwen4"}"#.to_vec(),
        };
        Model::new(&files, SamplingDefaults::default(), true, true).unwrap()
    }

    #[test]
    fn image_pad_spelled_in_user_text_beside_a_real_picture() {
        let model = seeing();
        let pad = model.tokenizer.as_ref().unwrap().marker(PICTURE_PAD).unwrap();
        let spelled = "<|image_pad|> <|vision_start|><|image_pad|><|vision_end|>";
        let content = json!([image("data:image/png;base64,iVBORw0KGgo="), {"type": "text", "text": spelled}]);
        let body = json!({"messages": [{"role": "user", "content": content}]});
        let asked = serde_json::from_value::<ChatRequest>(body).unwrap().check(&model, true).ok().unwrap();
        let Input::Ids { ids, pads, pictures } = asked.request.input else {
            panic!("a prompt with a picture is sent as ids");
        };
        assert_eq!((pictures.len(), pads.len()), (1, 1));
        assert_eq!(ids.iter().filter(|id| **id == pad).count(), 1);
        assert_eq!(ids[pads[0]], pad);
        // The picture's rows stand where it stands, and only there.
        let rows = crate::engine::expand(&ids, &pads, &[3]);
        assert_eq!(rows.len(), ids.len() + 2);
        assert_eq!(rows.iter().filter(|id| **id == pad).count(), 3);
        assert_eq!(rows[pads[0]..pads[0] + 3], [pad; 3]);
        assert_eq!(rows[pads[0] + 3..], ids[pads[0] + 1..]);
    }
}
