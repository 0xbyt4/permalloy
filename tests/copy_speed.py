#!/usr/bin/env python3
"""Tokens a second while a file is given back changed, and the lines that came back wrong, from a running server.

    python3 -I -B tests/copy_speed.py [--url http://127.0.0.1:8080] [--temperature 0] [--runs 1]

It asks for some of this repository's files (tests/copy_texts.py) back: as they are, with one name changed everywhere,
and with one name changed in a few places written as edit blocks. To compare PERMALLOY_COPY_RESUME=0, 1 and 2 (bench
build), start the server anew for each, with nothing else on the GPU."""
import argparse
import difflib
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copy_texts as texts

FILES = ["src/units.zig", "bench/sweep.py", "src/chat.zig"]
LINES = 150


def tasks(lines):
    """Kind, what is asked, and the lines that should come back (None: not checked)."""
    yield "same", "Give the whole file back exactly as it is, in one code block, and nothing else.", lines
    old = texts.names(lines)[0]
    ask = f"Rename `{old}` to `renamed_{old}` wherever it stands as a whole word"
    yield "rename", f"{ask}. Give the whole file back in one code block, and nothing else.", texts.rename(lines, old, f"renamed_{old}")
    yield "blocks", (f"{ask}. Do not write the whole file. For each place write a block: `<<<<<<< old`, the line and the three "
                     "lines before and after it as they are, `=======`, the same lines changed, `>>>>>>> new`."), None


def code(text):
    """The lines of the reply's first code block, or of the whole reply."""
    found = re.search(r"```[^\n]*\n(.*?)\n?```", text, re.S)
    return (found.group(1) if found else text).split("\n")


def wrong(want, got):
    """Lines of `want` that did not come back, and lines that came in their place or besides them."""
    return sum(max(b - a, d - c) for tag, a, b, c, d in difflib.SequenceMatcher(None, want, got, False).get_opcodes() if tag != "equal")


def ask(url, content, temperature, seed):
    body = {"messages": [{"role": "user", "content": content}], "temperature": temperature, "seed": seed,
            "reasoning_effort": "off", "max_tokens": 8000}
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as answer:
        reply = json.load(answer)
    return reply["choices"][0]["message"]["content"], reply["timings"]


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--runs", type=int, default=1)
    a = p.parse_args(argv)
    total = {}
    for run in range(a.runs):
        for name in FILES:
            with open(os.path.join(texts.ROOT, name), encoding="utf-8") as f:
                lines = f.read().split("\n")[:LINES]
            for kind, what, want in tasks(lines):
                text, t = ask(a.url, f"{what}\n\n```\n" + "\n".join(lines) + "\n```", a.temperature, run + 1)
                bad = "" if want is None else f", {wrong(want, code(text))} of {len(want)} lines wrong"
                print(f"{kind:8}{name:20}{t['predicted_n']:6} tokens {t['predicted_per_second']:7.1f} tok/s{bad}", flush=True)
                sums = total.setdefault(kind, [0, 0.0])
                sums[0] += t["predicted_n"]
                sums[1] += t["predicted_ms"]
    for kind, (n, ms) in total.items():
        print(f"{kind:8}{'all':20}{n:6} tokens {n * 1000 / ms:7.1f} tok/s")


if __name__ == "__main__":
    main(sys.argv[1:])
