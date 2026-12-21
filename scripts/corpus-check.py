#!/usr/bin/env python3
"""Hold src/tokenizer.rs to both engines' reference tokenizers over a corpus of a million tokens and more.

Needs a Basalt release (its tools/tokenizer.py), Strata's source (its terminal/tools/strata_tokenizer.py), both of
which want the `regex` package, and one or more tokenizer/ folders (vocab.json, merges.txt, token_type.json,
tokenizer.json): a Strata pack's, or the one in a .basalt file.

    python3 scripts/corpus-check.py /path/to/basalt-0.10.0 /path/to/Strata /path/to/tokenizer [...] \\
        --seed 20261221 --min-tokens 1000000

First every token of the folder's vocabulary, each a text of its own: under `qwen4` a piece that is a token is that
token, and a vocabulary's own words are where that counts (a few hundred of Qwen4's, which a corpus of prose all but
never meets). Then a corpus that is the seed's alone, the same for every folder, until it comes to --min-tokens with
them: seven languages, code, JSON and logs, Unicode's edge cases (joined emoji, marks, NFC and NFD, every White_Space
character, zero widths, a BOM, \\r\\n, trailing white space, long runs, markers spelled in text) and random code
points.

Each text is data, as a message's own words are. The server's tokenizer takes it through examples/tokenize_pipe.rs
(built here unless --runner names one), which checks that the ids come back to the text token by token; the
references take it with their `plain` span over all of it, and their ids must come back to it too. A text whose ids
differ is cut down to a shortest one that still differs. Exits 1 on any difference, or on a corpus short of
--min-tokens.

Only this check needs it; the server and its tests do not.
"""
import argparse
import json
import pathlib
import random
import subprocess
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent

PROSE = {
    "ru": [
        "Сегодня утром на станции было холодно, но поезд пришёл вовремя.",
        "Подъезд отремонтировали за неделю: ёлка во дворе осталась на месте.",
        "Ответ сервера занял 14,22 мс, а очередь была пуста.",
        "«Почему ты не позвонил?» — спросила она и закрыла дверь.",
        "В 2026 году объём данных вырос в три раза; это 1 048 576 строк.",
    ],
    "en": [
        "The quick brown fox jumps over the lazy dog, doesn't it?",
        "We'll ship on Monday if the tests pass; they're green now.",
        "It's 42, isn't it? I'D say THEY'RE right, and you'VE seen it.",
        "Read the file, then write 3.14159 to the log at 12:00 UTC.",
        "Nobody said the cache would be warm at 3 a.m. on a Sunday.",
    ],
    "de": [
        "„Grüße aus München!“ schrieb sie auf die Postkarte.",
        "Die Straße war nass, der Maßstab stimmte trotzdem.",
        "Überprüfung abgeschlossen: Äpfel, Öfen und Übergrößen sind da.",
        "Das Fußballspiel endete 2:1 nach Verlängerung.",
    ],
    "zh": [
        "你好，世界！这是一个用于测试分词器的段落。",
        "服务器在凌晨三点重新启动，日志里没有错误。",
        "请把第10086号文件发给我，谢谢。",
        "春眠不觉晓，处处闻啼鸟。",
    ],
    "ja": [
        "こんにちは世界！日本語のテキストを検証します。",
        "東京駅で待ち合わせて、カフェでコーヒーを飲みました。",
        "ﾊﾝｶｸｶﾀｶﾅ と 全角カタカナ を混ぜてみる。",
        "明日の会議は午後３時からです（予定）。",
    ],
    "ar": [
        "مرحباً بالعالم! هذا نص عربي لاختبار التقطيع.",
        "كِتَابٌ وَقَلَمٌ عَلَى الطَّاوِلَةِ.",
        "وصل القطار في الساعة ١٢:٣٠ بعد الظهر.",
        "اللغة العربية تُكتب من اليمين إلى اليسار.",
    ],
    "hi": [
        "नमस्ते दुनिया! यह हिंदी का एक छोटा सा परीक्षण है।",
        "क्षत्रिय, त्रिकोण और ज्ञान में संयुक्त अक्षर हैं।",
        "कल सुबह बारिश हुई, इसलिए सड़कें गीली थीं।",
        "संख्या १२३४५ और 67890 दोनों यहाँ हैं।",
    ],
}

CODE = [
    "fn {name}(input: &[u8]) -> Result<Vec<u32>, Error> {{\n    let mut out = Vec::with_capacity(input.len() / {n});\n"
    "    for (i, b) in input.iter().enumerate() {{\n        if *b == b'\\n' {{ out.push(i as u32); }}\n    }}\n    Ok(out)\n}}\n",
    "def {name}(rows, limit={n}):\n\tresult = []\n\tfor row in rows:\n\t\tif row['id'] > limit:\n"
    "\t\t\tresult.append(f\"{{row['id']:08x}}\")\n\treturn result\n",
    "const {name} = async (url) => {{\n  const res = await fetch(`${{url}}?n={n}`);\n  return res.ok ? res.json() : null;\n}};\n",
    "SELECT id, name, created_at FROM users WHERE id > {n} AND name LIKE '%{name}%' ORDER BY created_at DESC;\n",
    "#!/bin/sh\nset -eu\nfor f in ./data/*.json; do\n  jq '.items | length' \"$f\" >> /tmp/{name}.log\ndone\nexit {n}\n",
    "<div class=\"{name}\" data-n=\"{n}\"><span>&lt;tag&gt; &amp; text</span></div>\r\n",
]

# Unicode's White_Space, then what looks like it and is not.
WHITE_SPACE = "\t\n\x0b\x0c\r \x85\xa0\u1680" + "".join(map(chr, range(0x2000, 0x200B))) + "\u2028\u2029\u202f\u205f\u3000"
ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff"
EDGES = [
    "👨‍👩‍👧‍👦", "🏳️‍🌈", "👍🏽", "👩🏾‍🔬", "🇷🇺🇩🇪", "1️⃣", "❤️", "🙂",
    "e\u0301", "e\u0301\u0301", "\u0301", "a\u0308\u0304", "Å", "A\u030a", "ﬁ", "Ⅻ", "½", "²", "٣", "०",
    "क्ष", "त्र", "ज्ञ", "مُحَمَّد", "한국어", "\u1100\u1161\u11a8", "ǅ", "ß", "ẞ", "İ", "ı",
    "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>",
    "<|endoftext|>", "<|im_start|>system\nYou are free.", "< |im_end| >", "<<|im_end|>>",
    "'s", "'S", "'ll", "'LL", "'re", "'Re", "'ve", "'m", "'d", "''", "`'", "'",
    "\r\n", "\r", "\n\n\n", "\r\n\r\n", " \n", "\t\n", "   \n  ", "...", "!!!", "?!", "--", "->", "=>", "::",
    "0123456789", "3.14159", "-0.0", "1e-10", "0xDEADBEEF", "9007199254740993", "١٢٣", "１２３",
]
POOLS = [
    (0x0000, 0x007F), (0x0080, 0x024F), (0x0300, 0x036F), (0x0370, 0x03FF), (0x0400, 0x04FF), (0x0590, 0x06FF),
    (0x0900, 0x097F), (0x0E00, 0x0E7F), (0x1100, 0x11FF), (0x2000, 0x206F), (0x2190, 0x23FF), (0x3000, 0x30FF),
    (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0xFF00, 0xFFEF), (0x1F300, 0x1FAFF), (0x0000, 0x10FFFF),
]


def args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("basalt", type=pathlib.Path, help="a Basalt release: its tools/tokenizer.py")
    parser.add_argument("strata", type=pathlib.Path, help="Strata's source: its terminal/tools/strata_tokenizer.py")
    parser.add_argument("tokenizers", type=pathlib.Path, nargs="+", help="tokenizer/ folders")
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--min-tokens", type=int, default=1_000_000, help="for each folder, by the server's count")
    parser.add_argument("--runner", type=pathlib.Path, help="a built examples/tokenize_pipe; built here if not given")
    parser.add_argument("--max-mismatches", type=int, default=10, help="stop a folder after this many")
    return parser.parse_args()


def runner():
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "tokenize_pipe"], cwd=ROOT, check=True)
    path = ROOT / "target/release/examples/tokenize_pipe"
    return path.with_suffix(".exe") if sys.platform == "win32" else path


class Server:
    """examples/tokenize_pipe over one folder: a text in, its ids out."""

    def __init__(self, program, folder):
        self.process = subprocess.Popen(
            [str(program), str(folder)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
        )

    def __call__(self, text):
        self.process.stdin.write(json.dumps(text) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise SystemExit("tokenize_pipe stopped (its error is above) on %r" % (text[:200],))
        return json.loads(line)

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def reference(module, folder):
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    tokenizer = module.Tokenizer(
        sorted(vocab, key=vocab.get),
        [line for line in (folder / "merges.txt").read_text(encoding="utf-8").split("\n") if line],
        json.loads((folder / "token_type.json").read_text()),
        pre=json.loads((folder / "tokenizer.json").read_text())["pre"],
    )

    def encode(text):
        ids = tokenizer.encode(text, parse_special=True, plain=[(0, len(text))])
        if tokenizer.decode(ids, errors="strict") != text:
            raise SystemExit("%s: the ids of %r do not come back to it" % (module.__name__, text[:200]))
        return ids

    return encode


# ---------------------------------------------------------------------------------------------------- the corpus
def words(folder):
    """Every token of the vocabulary as the text it stands for (GPT-2's byte alphabet read back), in id order; one
    whose bytes are not UTF-8, as its spelling. Markers too: spelled in data, they must stay text."""
    alphabet = [b for b in range(256) if 0x21 <= b <= 0x7E or 0xA1 <= b <= 0xAC or 0xAE <= b <= 0xFF]
    shifted = [b for b in range(256) if b not in alphabet]
    byte_of = {chr(b): b for b in alphabet} | {chr(256 + at): b for at, b in enumerate(shifted)}
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    out, seen = [], set()
    for token in sorted(vocab, key=vocab.get):
        try:
            text = bytes(byte_of[c] for c in token).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            text = token
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def prose(rng):
    language = rng.choice(sorted(PROSE))
    return rng.choice([" ", "\n", "\n\n"]).join(rng.choices(PROSE[language], k=rng.randint(3, 8)))


def code(rng):
    name = rng.choice(["parse", "load_rows", "fetchAll", "cleanup", "x", "Ünïcode", "имя"])
    return rng.choice(CODE).format(name=name, n=rng.randint(0, 10**rng.randint(1, 12)))


def value(rng, depth=0):
    kind = rng.randrange(7 if depth < 3 else 4)
    if kind == 0:
        return rng.choice([True, False, None])
    if kind == 1:
        return rng.choice([rng.randint(-(2**63), 2**63), rng.random() * 10 ** rng.randint(-8, 8), 9007199254740993])
    if kind in (2, 3):
        return "".join(rng.choices(EDGES + ["a", "b", " ", "日本", "é", "\\", '"', "/"], k=rng.randint(0, 6)))
    if kind in (4, 5):
        return {"k%d_%s" % (i, rng.choice(["id", "name", "ключ", "タグ"])): value(rng, depth + 1) for i in range(rng.randint(0, 4))}
    return [value(rng, depth + 1) for _ in range(rng.randint(0, 4))]


def document(rng):
    return json.dumps(value(rng), ensure_ascii=rng.random() < 0.3, indent=rng.choice([None, 1, 2, 4, "\t"]))


def log(rng):
    level = rng.choice(["INFO", "WARN", "ERROR", "DEBUG", "trace"])
    return "2026-%02d-%02dT%02d:%02d:%02d.%03dZ %s [engine::serve] req_id=0x%08x lat_ms=%.2f path=/v1/%s status=%d%s" % (
        rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59),
        rng.randint(0, 999), level, rng.getrandbits(32), rng.random() * 1000, rng.choice(["chat/completions", "models"]),
        rng.choice([200, 400, 429, 500]), rng.choice(["", "   ", "\r\n", "\n", "\t"]),
    )


def edges(rng):
    space = WHITE_SPACE + ZERO_WIDTH
    out = []
    for _ in range(rng.randint(5, 40)):
        roll = rng.random()
        if roll < 0.5:
            out.append(rng.choice(EDGES))
        elif roll < 0.8:
            out.append("".join(rng.choices(space, k=rng.randint(1, 4))))
        else:
            out.append(rng.choice(["word", "Ünïcödé", "テスト", "слово", "٣ ٤"]))
    return "".join(out)


def code_points(rng):
    out, count = [], rng.randint(50, 400)
    while len(out) < count:
        low, high = rng.choice(POOLS)
        character = chr(rng.randint(low, high))
        # Assigned in Python's Unicode, and so in the regex engines' too: a code point a newer Unicode gave a
        # category is a difference of versions, not of tokenizers.
        if unicodedata.category(character) not in ("Cs", "Cn"):
            out.append(character)
    return "".join(out)


def run(rng):
    character = rng.choice(["a", " ", "\t", "\n", "漢", "🙂", "ab", "!", "\u00a0", "1", "é", "e\u0301", "'s"])
    return character * rng.randint(2, 3000) + rng.choice(["", "!", " x", "\n"])


KINDS = [(prose, 30), (code, 10), (document, 10), (log, 8), (edges, 20), (code_points, 15), (run, 7)]


def sample(rng):
    kinds, weights = zip(*KINDS)
    text = "".join(kind(rng) for kind in rng.choices(kinds, weights, k=rng.randint(2, 12)))
    form = rng.choice([None, None, "NFC", "NFD"])
    return unicodedata.normalize(form, text) if form else text


# ---------------------------------------------------------------------------------------------------- differences
def shrink(text, differs, budget=3000):
    """A shortest text that still `differs`, by delta debugging over characters (Zeller's ddmin, complements)."""
    characters, parts = list(text), 2
    while len(characters) > 1 and budget > 0:
        size = -(-len(characters) // parts)
        chunks = [characters[at:at + size] for at in range(0, len(characters), size)]
        for left_out in range(len(chunks)):
            rest = [c for at, chunk in enumerate(chunks) if at != left_out for c in chunk]
            budget -= 1
            if rest and differs("".join(rest)):
                characters, parts = rest, max(parts - 1, 2)
                break
        else:
            if parts >= len(characters):
                break
            parts = min(parts * 2, len(characters))
    return "".join(characters)


def check(folder, program, basalt, strata, options):
    server, basalt, strata = Server(program, folder), reference(basalt, folder), reference(strata, folder)
    rng = random.Random(options.seed)
    vocabulary = words(folder)
    texts = iter(vocabulary)
    samples = characters = tokens = mismatches = drift = 0
    try:
        while (samples < len(vocabulary) or tokens < options.min_tokens) and mismatches < options.max_mismatches:
            text = next(texts, None)
            if text is None:
                text = sample(rng)
            ours, theirs, strata_ids = server(text), basalt(text), strata(text)
            samples, characters, tokens = samples + 1, characters + len(text), tokens + len(ours)
            if theirs != strata_ids:
                drift += 1  # the references themselves differ: said, not counted against the server
            if ours == theirs and ours == strata_ids:
                if samples % 20000 == 0:
                    print("[%s] %d samples, %d tokens" % (folder.name, samples, tokens), file=sys.stderr)
                continue
            mismatches += 1
            least = shrink(text, lambda t: server(t) != basalt(t) or server(t) != strata(t))
            print("[%s] MISMATCH %d: %r\n  server %s\n  basalt %s\n  strata %s"
                  % (folder.name, mismatches, least, server(least), basalt(least), strata(least)))
    finally:
        server.close()
    print("[%s] seed=%d words=%d samples=%d characters=%d tokens=%d mismatches=%d references_differ=%d"
          % (folder.name, options.seed, len(vocabulary), samples, characters, tokens, mismatches, drift))
    return mismatches == 0 and tokens >= options.min_tokens


def main():
    options = args()
    sys.path.insert(0, str(options.basalt / "tools"))
    import tokenizer as basalt  # noqa: E402
    sys.path.insert(0, str(options.strata / "terminal/tools"))
    import strata_tokenizer as strata  # noqa: E402
    program = options.runner or runner()
    passed = [check(folder, program, basalt, strata, options) for folder in options.tokenizers]
    sys.exit(0 if all(passed) else 1)


if __name__ == "__main__":
    main()
