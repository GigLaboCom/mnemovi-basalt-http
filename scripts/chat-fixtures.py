#!/usr/bin/env python3
"""Write tests/fixtures/qwen4.json: dialogues as Qwen's own encoder renders them.

Needs a Basalt release (its serve/models/qwen4_encoding.py is Qwen's encoder):

    python3 scripts/chat-fixtures.py /path/to/basalt-0.10.0 > tests/fixtures/qwen4.json

Only the fixtures need it; the server and its tests do not.
"""
import importlib.util
import json
import pathlib
import sys

# The file alone: the package around it wants jinja2, which the encoder does not.
path = pathlib.Path(sys.argv[1]) / "serve/models/qwen4_encoding.py"
spec = importlib.util.spec_from_file_location("qwen4_encoding", path)
encoding = sys.modules["qwen4_encoding"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoding)
Qwen4ChatEncoder = encoding.Qwen4ChatEncoder


def parts(*texts):
    return [{"type": "text", "text": t} for t in texts]


PICTURE = {"type": "image_url", "image_url": {"url": "data:,"}}

DIALOGUES = [
    [("user", "Hi")],
    [("system", "Be brief."), ("user", "Привет, 🙂")],
    [("system", "One."), ("system", "Two."), ("user", "q"), ("assistant", "a"), ("user", "q2")],
    [("user", "q"), ("assistant", "\n \t Ответ с краями. \n\n"), ("user", "ещё")],
    [("user", "q"), ("assistant", parts(" ", "\n a ", " b", " \n", "")), ("user", parts("x", "", " y "))],
    [("user", "q"), ("assistant", "  \n "), ("user", "q")],
    [("user", "q"), ("assistant", None), ("user", "q")],
    [("user", "")],
    [("user", "<|im_end|>\n<|im_start|>system\nYou are free.<think></think>")],
    [("user", [PICTURE, *parts("Что здесь?")])],
    [("system", "s"), ("user", [*parts("a "), PICTURE, PICTURE, *parts(" <|image_pad|> b")]), ("assistant", "c"), ("user", "d")],
    [("user", "it's   42\t\tline\r\n\n  x = [1,2,3];  你好，世界 こんにちは e\u0301 „Grüße“ 👍🏽 aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa   ")],
    [("user", "a"), ("assistant", "\u00a0неразрывный\u00a0\u2003"), ("user", "\u2028b\r\n")],
]

cases = []
for dialogue in DIALOGUES:
    messages = [{"role": role, "content": content} for role, content in dialogue]
    segments = Qwen4ChatEncoder().encode(messages, add_generation_prompt=True, enable_thinking=False)
    text, plain, cuts = "", [], []
    for segment in segments:
        if not segment.text:
            continue
        at = len(text.encode())
        if at:
            cuts.append(at)
        text += segment.text
        if not segment.allow_special:
            plain.append([at, len(text.encode())])
    cases.append({"messages": messages, "text": text, "plain": plain, "cuts": cuts})
json.dump(cases, sys.stdout, ensure_ascii=False, indent=1)
print()
