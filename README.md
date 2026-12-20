# mnemovi-basalt-http

`basalt-http`, an OpenAI-compatible HTTP server over [Basalt](https://github.com/jesdga95/basalt)'s
engine: one Rust binary that starts `basalt --serve` and speaks its line
protocol. No Python at run time. It is being built as the local companion of
MnemoVi, and serves any client that speaks OpenAI's API. A proof of concept, and
not a project of Basalt's authors.

```text
client ──HTTP──▶ basalt-http ──stdin/stdout──▶ basalt --serve ──▶ GPU
```

## Run

```sh
cargo build --release
target/release/basalt-http --config basalt.run.json     # http://127.0.0.1:8089/v1
```

The configuration is a Basalt run configuration:

```json
{
  "exe": "/opt/basalt/bin/basalt",
  "args": ["--model", "/models/Qwen4-35B-A3B-NVFP4.basalt",
           "--kv", "int8", "--max-context", "32768", "--grammar", "on"],
  "cwd": "/opt/basalt",
  "env": {"LD_LIBRARY_PATH": "/opt/cuda-13.2/lib"},
  "engine_ready_s": 900,
  "model_name": "Qwen4-35B-A3B"
}
```

`--grammar on` is what holds an answer to a JSON schema; without it a request
with `response_format` is refused.

Where a model's experts are split between the card and the processor, the same
request does not give the same answer twice, at temperature 0 or with a `seed`
either: which expert runs where changes the last bits, and the engine moves
them as it works. `--reproducible` does not change that (measured 2026-12-20,
Basalt 0.10.0, RTX 5070 Ti 16 GB).

| option | environment | default | |
|---|---|---|---|
| `--config` | `BASALT_HTTP_CONFIG` | | the run configuration |
| `--bind` | `BASALT_HTTP_BIND` | `127.0.0.1:8089` | any address but loopback needs a key |
| | `BASALT_HTTP_API_KEY` | none | asked for as `Authorization: Bearer …` |
| `--queue` | `BASALT_HTTP_QUEUE` | 16 | requests that may wait |
| `--queue-wait` | `BASALT_HTTP_QUEUE_WAIT` | 120 | seconds one may wait |

`RUST_LOG=basalt_http=debug` sets the log. A request is logged by its sizes and
times, never by its text.

## What it answers

* `GET /health`: 200 once the model is loaded, 503 before.
* `GET /v1/models`: the one model. The name in a request is not checked.
* `POST /v1/chat/completions`: whole, or streamed with `"stream": true`.

Taken: `messages` (system, developer, user, assistant; text), `max_tokens`,
`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`,
`frequency_penalty`, `presence_penalty`, `seed`, `stop`, `stream_options`,
`response_format` (`json_object`, `json_schema`). What a request leaves out
comes from the model file. Thinking is always off.

Refused with 400, by name: tools, images, `n` above 1, `logprobs`,
`logit_bias`, thinking switched on.

| status | when |
|---|---|
| 400 | the request's own fault; `context_length_exceeded` when the prompt does not fit |
| 401 | a wrong or missing key |
| 502 | the engine failed during the request; it is started again |
| 503 + `Retry-After` | the model is loading, the queue is full, or the wait was too long |

The engine runs one request at a time. A client that disconnects stops its own
answer, so the next one starts at once.

## How it is made

| file | |
|---|---|
| `src/engine.rs` | the process, the queue, the line protocol |
| `src/chat.rs` | a dialogue as Qwen4's prompt |
| `src/model.rs` | the `.basalt` file: token bytes, chat protocol, sampling defaults |
| `src/openai.rs` | the request checked, errors in OpenAI's shape |
| `src/server.rs` | the routes, the answer whole and streamed |
| `src/stop.rs` | stop sequences |

The engine tokenizes the prompt itself (`GENT`, Basalt 0.4.1 and later), so
there is no tokenizer here. `tests/fixtures/qwen4.json` is the work of Qwen's
own encoder, and `src/chat.rs` is held to it byte for byte
(`scripts/chat-fixtures.py` writes it again). `tests/http.rs` runs the real
program over HTTP with a fake engine: no GPU, no model.

```sh
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

## Licence

MIT, see [LICENSE](LICENSE); as are Basalt and Strata, whose notices are in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). The engine and the model are not
included: get Basalt from its own releases, and mind the model's own licence.
