# mnemovi-basalt-http

`basalt-http`, an OpenAI-compatible HTTP server over [Basalt](https://github.com/jesdga95/basalt)'s
engine: one Rust binary that starts `basalt --serve` and speaks its line
protocol. No Python at run time. It is being built as the local companion of
MnemoVi, and serves any client that speaks OpenAI's API. A proof of concept, and
not a project of Basalt's authors.

```text
client ──HTTP──▶ basalt-http ──stdin/stdout──▶ basalt --serve ──▶ GPU
```

## Get it

|                 |                                                                                                                                             |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Linux, x86-64   | [basalt-http-linux-x64.tar.gz](https://github.com/GigLaboCom/mnemovi-basalt-http/releases/latest/download/basalt-http-linux-x64.tar.gz)     |
| Linux, ARM64    | [basalt-http-linux-arm64.tar.gz](https://github.com/GigLaboCom/mnemovi-basalt-http/releases/latest/download/basalt-http-linux-arm64.tar.gz) |
| Windows, x86-64 | [basalt-http-windows-x64.zip](https://github.com/GigLaboCom/mnemovi-basalt-http/releases/latest/download/basalt-http-windows-x64.zip)       |
| Windows, ARM64  | [basalt-http-windows-arm64.zip](https://github.com/GigLaboCom/mnemovi-basalt-http/releases/latest/download/basalt-http-windows-arm64.zip)   |

One program, nothing to install beside it. The engine comes from
[Basalt's releases](https://github.com/jesdga95/basalt/releases), and the model
apart from both.

```sh
curl -LO https://github.com/GigLaboCom/mnemovi-basalt-http/releases/latest/download/basalt-http-linux-x64.tar.gz
curl -LO https://github.com/GigLaboCom/mnemovi-basalt-http/releases/latest/download/SHA256SUMS
sha256sum --check --ignore-missing SHA256SUMS
tar -xzf basalt-http-linux-x64.tar.gz
```

`gh attestation verify basalt-http-linux-x64.tar.gz --repo GigLaboCom/mnemovi-basalt-http`
shows that the file was built here, from which commit. The Windows programs are
not signed, so SmartScreen asks before the first start.

`release.json` names the release's files with their sizes and sums, and the
engine, the library and the model it was tried with (`companion.json`), for a
program that installs them all. MnemoVi does, and takes only one signed with a
key that it knows: Ed25519 over the JSON without `signatures`, in the canonical
form of RFC 8785, as its plugins are signed.

## Run

```sh
basalt-http --config basalt.run.json     # http://127.0.0.1:8089/v1
```

The configuration is a Basalt run configuration:

```json
{
  "exe": "/opt/basalt/bin/basalt",
  "args": [
    "--model",
    "/models/Qwen4-35B-A3B-NVFP4.basalt",
    "--kv",
    "int8",
    "--max-context",
    "32768",
    "--grammar",
    "on",
    "--vision",
    "--vram-elastic"
  ],
  "cwd": "/opt/basalt",
  "env": { "LD_LIBRARY_PATH": "/opt/cuda-13.2/lib" },
  "engine_ready_s": 900,
  "model_name": "Qwen4-35B-A3B"
}
```

Three of the engine's switches open something here, and without them a request
that needs it is refused:

- `--grammar on`: an answer held to a JSON schema (`response_format`);
- `--vision`: pictures in a message;
- `--vram-elastic`: `POST /v1/vram`.

Where a model's experts are split between the card and the processor, the same
request does not give the same answer twice, at temperature 0 or with a `seed`
either: which expert runs where changes the last bits, and the engine moves
them as it works. `--reproducible` does not change that (measured 2026-12-20,
Basalt 0.10.0, RTX 5070 Ti 16 GB).

| option                 | environment              | default          |                                                                              |
| ---------------------- | ------------------------ | ---------------- | ---------------------------------------------------------------------------- |
| `--config`             | `BASALT_HTTP_CONFIG`     |                  | the run configuration                                                        |
| `--bind`               | `BASALT_HTTP_BIND`       | `127.0.0.1:8089` | any address but loopback needs a key or `--access`                           |
|                        | `BASALT_HTTP_API_KEY`    | none             | asked for as `Authorization: Bearer …`; an admin                             |
| `--access`             | `BASALT_HTTP_ACCESS`     | none             | who may use it: see [In a company network](#in-a-company-network)            |
| `--allow`              | `BASALT_HTTP_ALLOW`      | all              | the only addresses requests are taken from, comma-separated; loopback always |
| `--queue`              | `BASALT_HTTP_QUEUE`      | 16               | requests that may wait                                                       |
| `--queue-wait`         | `BASALT_HTTP_QUEUE_WAIT` | 120              | seconds one may wait                                                         |
| `--unloaded`           | `BASALT_HTTP_UNLOADED`   | off              | start without the model                                                      |
| `--until-stdin-closes` |                          | off              | stop when standard input closes, for a program that starts this one          |
| `--update`             | `BASALT_HTTP_UPDATE`     | `auto`           | a newer version: `auto`, `notify` or `off`; see [Updates](#updates)          |

`RUST_LOG` sets the log (`info`). A request is logged by its sizes and
times, never by its text.

## Updates

The server keeps itself up to date. A few minutes after its start and then once
a day it asks GitHub for this repository's newest `release.json`. The request
says nothing of the server or the computer, but GitHub sees the address it comes
from. `--update` says what then happens:

- `auto`: a newer version is fetched and checked at once, and installed in a
  quiet moment: no request runs or waits and none has for ten minutes, the model
  is not loading or unloading, and no memory of the card is lent. The engine is
  ended, the program replaced, and the new version goes on with the same
  arguments and the model loaded or not, as it was. A load takes its minute.
- `notify`: it is told of once in the log, and in `/v1/status`.
- `off`: nobody is asked. So it is with `--until-stdin-closes` too, whatever
  `--update` says: there the program that started the server sees to it.

A release is taken only if a key built into the program signed it, if it is
this program's and newer than the one that runs, and if the archive has the size
and the SHA-256 that were signed. The new program must also start and say its
version before it is put in place.

The version before stays beside the program as `basalt-http.previous`. It is put
back if the new one ends before it serves as far as the old one did: it listens,
and the model is loaded if it was. That version is then not offered again
(`basalt-http.update.json` remembers it). After an error the new version sees to
this itself. After a crash the next start does, by systemd or by hand.

`"update": {"version": "0.3.0", "waits_for": "quiet"}` in `/v1/status` is a newer
version and what it waits for: `download`, `requests`, `engine`, `vram`, `quiet`
(the ten minutes), or `install` where a person has to do it.

```sh
basalt-http update --check   # exit code 1: there is a newer version
basalt-http update           # install it now; restart a running server yourself
```

`update` ends with 0 when there is nothing newer or it is installed, and with 2
when it failed or the release was refused.

The program replaces its own file, so the user it runs as must be able to write
the folder it lies in. Where it cannot, as in `/usr/local/bin`, the server only
tells, as with `notify`.

## In a company network

One machine with the card, for the people on a list. None of it is on unless
asked for.

```sh
sudo -u basalt basalt-http access add anna --file /etc/mnemovi/access.json
sudo -u basalt basalt-http access add boris --admin --file /etc/mnemovi/access.json
sudo -u basalt basalt-http access remove anna --file /etc/mnemovi/access.json
sudo -u basalt basalt-http access list --file /etc/mnemovi/access.json
```

`access add` prints the token once, with the line to paste into MnemoVi
(`--address host:port` where the host name is not how people reach it). The
file keeps only the tokens' SHA-256, for its owner's eyes; the server reads it
again when it changes, so `remove` needs no restart. A client sends
`Authorization: Bearer <token>`, or Basic with the name and the token.

A `user` asks (`/v1/chat/completions`, `/v1/models`, `/v1/status`); only an
`admin`, and the key, load, unload and lend the card, so that no one person
unloads the model for everyone (403 for the others). `--allow
192.168.1.0/24,fd00::/8` takes requests from those addresses only; loopback
always. The log names who asked, never the token.

```ini
# /etc/systemd/system/basalt-http.service
[Unit]
Description=basalt-http
After=network-online.target

[Service]
User=basalt
# BASALT_HTTP_API_KEY=…, an administrator's own key; mode 0600
# BASALT_HTTP_UPDATE=notify, where the program is not to replace itself
EnvironmentFile=/etc/mnemovi/basalt-http.env
ExecStart=/opt/basalt-http/basalt-http --config /opt/basalt-http/basalt.run.json --bind 0.0.0.0:8089 --access /etc/mnemovi/access.json --allow 192.168.1.0/24
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

For updates the folder `/opt/basalt-http` belongs to the service's user, by
`sudo chown basalt: /opt/basalt-http`, and a unit with `ProtectSystem=` names it
in `ReadWritePaths=`. The process stays the same through an update, so systemd
sees no restart. `Restart=on-failure` is what brings the old version back after a
crash of a new one.

Without HTTPS a token crosses the network in plain text: for HTTPS put Caddy in
front (`reverse_proxy 127.0.0.1:8089`, with `--bind 127.0.0.1:8089`).

## What it answers

- `GET /health`: 200 when a request would be taken, 503 while the model loads
  or unloads.
- `GET /v1/models`: the one model. The name in a request is not checked.
- `POST /v1/chat/completions`: whole, or streamed with `"stream": true`.

Taken: `messages` (system, developer, user, assistant), `max_tokens`,
`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`,
`frequency_penalty`, `presence_penalty`, `seed`, `stop`, `stream_options`,
`response_format` (`json_object`, `json_schema`). What a request leaves out
comes from the model file. Thinking is always off.

A user's message may hold pictures, as `image_url` parts with a `data:` URL in
base64: JPEG, PNG, GIF or BMP, 64 MiB for the whole request. An address or a
path is refused: the server fetches nothing and opens no file a request names.
A picture is read as it is stored, so turn one whose EXIF says it lies on its
side; `detail` is read past. On its way to the engine it lies for a moment in a
folder only this user can open.

Refused with 400, by name: tools, `n` above 1, `logprobs`, `logit_bias`,
thinking switched on.

| status              | when                                                                              |
| ------------------- | --------------------------------------------------------------------------------- |
| 400                 | the request's own fault; `context_length_exceeded` when the prompt does not fit   |
| 401                 | a wrong or missing key                                                            |
| 409                 | the engine will not lend the memory, and why                                      |
| 502                 | the engine failed during the request; it is started again                         |
| 503 + `Retry-After` | the model is loading or was unloaded, the queue is full, or the wait was too long |

The engine runs one request at a time. A client that disconnects stops its own
answer, so the next one starts at once.

## Sharing the card

A program that needs the card for a while asks for a part of it, or for all of
it. Each order is answered when it is done, so the memory is free by then.

|                                         |                                                                                                                                     |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `GET /v1/status`                        | `loaded`, `loading`, `unloading` or `unloaded`; the context; the engine's memory figures after the last order; the server's version |
| `POST /v1/vram` `{"reserve_mib": 3500}` | keep that much of the card free; `null` gives back what was lent                                                                    |
| `POST /v1/unload` `{}`                  | end the engine                                                                                                                      |
| `POST /v1/load` `{}`                    | load the model                                                                                                                      |

`/v1/status` also names the computer the server runs on, so that an app tells
"this computer" from another one whatever address it reached the server by:

```json
"machine": {"id": "3cc49d34…", "name": "office-pc", "addresses": ["192.168.1.10", "fe80::1"]}
```

- `id`: lowercase hex of SHA-256 over `mnemovi-companion-machine:` and the
  system's machine id, trimmed and in lowercase (Linux `/etc/machine-id`, macOS
  `IOPlatformUUID`, Windows `MachineGuid`). The id itself is never sent; where it
  cannot be read, `id` is left out. For the id `ABC-def\n` it is
  `3cc49d34e5e5ec1f77e299250cfbbf27821f51adb4e26bc36fe08682834f50c9`.
- `name`: the host name. `addresses`: its addresses but loopback, IPv4 first,
  read anew on each call.
- Like every route but `/health`, it is answered only with the key, where one is
  asked for.

`{}` goes as JSON (`Content-Type: application/json`). `curl -X POST` with no
body is taken too, but not from a page in a browser, which names its origin:
so no site can unload the model unasked.

- An order waits for the request at work and goes before those that wait. An
  unload sends these away with 503, so that they do not load the model again.
- A request to an unloaded model loads it and waits; those that come while it
  loads are told 503.
- What the engine gives up of the card it keeps in RAM, and it refuses (409)
  where there is too little. It works on as before.
- A figure given while no model is loaded is kept for the next load, and what
  is lent stays lent when the engine dies and is started again.
- The body must be sent as `application/json`, so that a page in a browser
  cannot give these orders.

Measured on an RTX 5070 Ti 16 GB with 32 GB of RAM, Basalt 0.10.0,
Qwen4-35B-A3B NVFP4, a context of 32768 (2026-12-20, one run):

|                                              | time  | card in use             |
| -------------------------------------------- | ----- | ----------------------- |
| load                                         | 58 s  | 15.2 GB                 |
| `reserve_mib` 2500                           | 1.2 s | 13.7 GB                 |
| `reserve_mib` 3500                           | 0.9 s | 12.6 GB                 |
| `reserve_mib` 12000, with 9.5 GB of RAM free | 2.5 s | 6.0 GB                  |
| `null` after that                            | 3.0 s | 15.2 GB                 |
| unload, with no request at work              | 2.3 s | 1.0 GB, other programs' |

A picture 1280 wide and an answer of 70 to 190 tokens took 0.9 to 1.7 s.

## How it is made

| file               |                                                                                                       |
| ------------------ | ----------------------------------------------------------------------------------------------------- |
| `src/lib.rs`       | the server, for this program and for [strata-http](https://github.com/GigLaboCom/mnemovi-strata-http) |
| `src/engine.rs`    | the process, the queue, the line protocol                                                             |
| `src/chat.rs`      | a dialogue as Qwen4's prompt                                                                          |
| `src/tokenizer.rs` | text to token ids, for a prompt with a picture                                                        |
| `src/model.rs`     | token ids to text, sampling defaults                                                                  |
| `src/pack.rs`      | the `.basalt` file                                                                                    |
| `src/openai.rs`    | the request checked, errors in OpenAI's shape                                                         |
| `src/server.rs`    | the routes, the answer whole and streamed                                                             |
| `src/stop.rs`      | stop sequences                                                                                        |
| `src/update/`      | the newer version: asked for, checked, put in place, taken back                                       |

The engine tokenizes a prompt of text by itself (`GENT`, Basalt 0.4.1 and
later); one with a picture it takes only as ids (`GENI`), which is what the
tokenizer here is for. It came from [Wipemark](https://github.com/GigLaboCom/wipemark-app),
by its owner's leave under this repository's licence.

Basalt's engine reads a picture itself (`ENC`). Strata's has a program beside it
for that, `strata-vision`: a run configuration that names it under `reader`
(`exe`, `mmproj`, `gpu`, `max_tokens`, `env`, `ready_s`) has it started before
the engine, asked between two answers, never during one, and ended with the
engine. strata-http's README shows one.

A picture's rows go to the engine in a file that `GENI` names. Neither engine
takes quotes in that line: Strata ends the path at its first space, Basalt (0.8
and later) at its last. Where the temporary folder has a space in its path (a
Windows user called "John Smith"), the file is made in a folder of the engine's
working directory (`cwd`) instead and named from there.

`tests/fixtures/qwen4.json` is the work of Qwen's own encoder, and
`src/chat.rs` is held to it byte for byte (`scripts/chat-fixtures.py`);
`tests/fixtures/tokens.json` is the same prompts by Basalt's own reference
tokenizer, and `src/tokenizer.rs` is held to it id for id
(`scripts/token-fixtures.py`). `tests/http.rs` runs the real program over HTTP
with a fake engine: no GPU, no model. `tests/http/update.rs` has it update itself
from a GitHub on loopback, with releases signed by a key made on the spot.

A model whose files do not fit together is refused at start, whether or not
the server tokenizes: a section of a `.basalt` file whose sha256 is not the
one its header gives, a `token_type.json` of another length than `vocab.json`,
ids that are not each of `0..` its length once, a `merges.txt` line that is not
two tokens or repeats a pair, a pre-tokenizer or a normalizer this build does
not have.

`scripts/corpus-check.py` holds the tokenizer to both engines' reference
tokenizers id for id, over every token of a vocabulary and then a corpus of a
million tokens and more that its seed makes, through
`examples/tokenize_pipe.rs`; that also times one piece with no white space of
10 KiB, 100 KiB and 1 MiB (`--bench`), where the time must not grow with the
square of the length.

```sh
cargo build --release   # target/release/basalt-http
cargo test
BASALT_HTTP_TEST_MODEL=/models/Qwen4-35B-A3B-NVFP4.basalt cargo test -- --ignored   # the tokenizer; no GPU
cargo run --release --example tokenize_pipe -- /models/Qwen4-35B-A3B-NVFP4.basalt --bench
python3 scripts/corpus-check.py /path/to/basalt-0.10.0 /path/to/Strata /path/to/pack/tokenizer   # needs `regex`
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

A tag `vX.Y.Z` that is the version in `Cargo.toml` builds the release
(`.github/workflows/release.yml`) and leaves it as a draft, whose `release.json`
a person signs before publishing it.

## Licence

MIT, see [LICENSE](LICENSE); as are Basalt and Strata, whose notices are in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) beside llama.cpp's and Qwen's. The engine and the model are not
included: get Basalt from its own releases, and mind the model's own licence.
