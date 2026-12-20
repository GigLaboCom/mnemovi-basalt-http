#!/usr/bin/env python3
"""Write tests/fixtures/tokens.json: the ids of every prompt of tests/fixtures/qwen4.json.

They are the work of Basalt's own reference tokenizer (its tools/tokenizer.py, which needs the
`regex` package) over a model's `tokenizer/` files:

    python3 scripts/token-fixtures.py /path/to/basalt-0.10.0 /path/to/tokenizer > tests/fixtures/tokens.json

Only the fixtures need it; the server and its tests do not.
"""
import json
import pathlib
import sys

basalt, files = map(pathlib.Path, sys.argv[1:3])
sys.path.insert(0, str(basalt / "tools"))
from tokenizer import Tokenizer  # noqa: E402

vocab = json.loads((files / "vocab.json").read_text(encoding="utf-8"))
tokenizer = Tokenizer(
    sorted(vocab, key=vocab.get),
    [line for line in (files / "merges.txt").read_text(encoding="utf-8").split("\n") if line],
    json.loads((files / "token_type.json").read_text()),
    pre=json.loads((files / "tokenizer.json").read_text())["pre"],
)
cases = json.loads((pathlib.Path(__file__).parent.parent / "tests/fixtures/qwen4.json").read_text(encoding="utf-8"))
ids = []
for case in cases:
    # The fixture's offsets are bytes, the tokenizer's are characters.
    raw = case["text"].encode()
    at = lambda offset: len(raw[:offset].decode())  # noqa: E731
    plain = [(at(a), at(b)) for a, b in case["plain"]]
    ids.append(tokenizer.encode(case["text"], parse_special=True, plain=plain, cuts=[at(c) for c in case["cuts"]]))
print("[\n" + ",\n".join(json.dumps(case, separators=(",", ":")) for case in ids) + "\n]")
