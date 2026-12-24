#!/usr/bin/env python3
"""Texts for tests/copy_sim.zig: a prompt that holds a source file, and the reply that gives it back changed.

    python3 -I -B tests/copy_texts.py [FILE...] > texts.txt

Each file (by default some of this repository's) is edited in the ways an agent edits files: not at all, one name changed
everywhere, small changes all over, one function written anew, lines put in, blocks taken out, indented further, or as
old and new blocks of a few places. No model and no tokenizer file: words, single digits, runs of signs and runs of
spaces become ids, as the tokenizer's split cuts them, and rare long words fall into pieces. The edits are the same
at every run. A case is two lines: `name prompt-tokens all-tokens`, then the ids."""
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["src/units.zig", "src/http.zig", "src/chat.zig", "tools/dense_weights.py", "bench/sweep.py", "tests/faults.py", "docs/API.md"]
MOST_LINES = 320
END = 248046  # the end of a turn
SPLIT = re.compile(r"[^\r\n\w]?[^\W\d_]+|\d| ?(?:[^\s\w]|_)+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

ids = {}
common = {}


def pieces(text):
    out = []
    for part in SPLIT.findall(text):
        word = part.strip()
        # A long word that is rare in the texts is not one token.
        if len(word) > 7 and word.isalpha() and common.get(word, 0) < 6:
            cut = len(part) - len(word)
            out.append(part[: cut + 5])
            out += [word[i : i + 5] for i in range(5, len(word), 5)]
        else:
            out.append(part)
    return out


def tokens(text):
    return [ids.setdefault(p, len(ids) + 1000) for p in pieces(text)]


def names(lines):
    """Names that stand on 5 to 25 lines, the most frequent first."""
    count = {}
    for line in lines:
        for w in set(re.findall(r"\b[A-Za-z][A-Za-z_]{4,}\b", line)):
            count[w] = count.get(w, 0) + 1
    return sorted((w for w, n in count.items() if 5 <= n <= 25), key=lambda w: (-count[w], w))


def rename(lines, old, new):
    return [re.sub(rf"\b{old}\b", new, line) for line in lines]


def small_edit(line, rng):
    """One line, changed as a fix changes it: a number, a word more, a word less, another word, a line more or none."""
    pad = line[: len(line) - len(line.lstrip())]
    kind = rng.choice(["number", "more", "less", "word", "put in", "take out"])
    words = line.split(" ")
    if kind == "number" and re.search(r"\d", line):
        return [re.sub(r"\d+", lambda m: str(int(m.group()) + rng.randint(1, 9)), line, count=1)]
    if kind == "put in":
        return [line, f"{pad}check(value_{rng.randint(1, 9)}, limit);"]
    if kind == "take out":
        return []
    full = [i for i, w in enumerate(words) if w]
    if len(full) < 3:
        return [line + " // kept"]
    i = rng.choice(full[1:])
    if kind == "less":
        return [" ".join(words[:i] + words[i + 1 :])]
    if kind == "more":
        return [" ".join(words[:i] + ["extra", "+"] + words[i:])]
    return [" ".join(words[:i] + ["changed_value"] + words[i + 1 :])]


def scattered(lines, rng, gap):
    out, left = [], rng.randint(1, 2 * gap)
    for line in lines:
        left -= 1
        if left <= 0 and line.strip():
            out += small_edit(line, rng)
            left = rng.randint(1, 2 * gap)
        else:
            out.append(line)
    return out


def anew(lines, rng, count):
    """`count` lines in the middle written anew, from words of the file in another order."""
    at = len(lines) // 2
    words = [w for line in lines for w in line.split()]
    fresh = ["    " + " ".join(rng.choice(words) for _ in range(rng.randint(4, 9))) for _ in range(count)]
    return lines[:at] + fresh + lines[at + count :]


def comments(lines, rng):
    out = []
    for line in lines:
        if re.match(r"\s*(pub fn|fn|def|class|test|##)\b", line):
            pad = line[: len(line) - len(line.lstrip())]
            word = (re.findall(r"[A-Za-z]{3,}", line) + ["this", "this"])[1]
            out.append(f"{pad}// {rng.choice(['Does', 'Handles', 'Builds', 'Checks'])} {word} for the {rng.choice(['caller', 'server', 'reader'])}.")
        out.append(line)
    return out


def taken_out(lines, rng):
    out, i = [], 0
    while i < len(lines):
        n = rng.randint(25, 60)
        out += lines[i : i + n]
        i += n + rng.randint(3, 12)
    return out


def blocks(lines, rng, count):
    """An edit call's text: a few places, each as the old lines and the new ones."""
    out = []
    for at in sorted(rng.sample(range(0, max(1, len(lines) - 14)), min(count, max(1, len(lines) - 14)))):
        old = lines[at : at + rng.randint(4, 14)]
        k = rng.randrange(len(old))
        new = old[:k] + small_edit(old[k], rng) + old[k + 1 :]
        out += ["<<<<<<< old", *old, "=======", *new, ">>>>>>> new", ""]
    return out


def quotes(lines, rng, words):
    """An answer that explains the file and quotes a few pieces of it."""
    out = []
    for _ in range(8):
        out.append(" ".join(rng.choice(words) for _ in range(rng.randint(25, 60))) + ".")
        at = rng.randrange(max(1, len(lines) - 6))
        out += ["", "```", *lines[at : at + rng.randint(2, 6)], "```", ""]
    return out


def cases(name, lines, rng, words):
    yield "same", lines
    for old in names(lines)[:1]:
        yield "rename", rename(lines, old, "renamed")
    for old in names(lines)[1:2]:
        yield "rename_longer", rename(lines, old, "another_" + old + "_name")
    yield "edits_10", scattered(lines, rng, 10)
    yield "edits_40", scattered(lines, rng, 40)
    yield "anew", anew(lines, rng, 20)
    yield "comments", comments(lines, rng)
    yield "taken_out", taken_out(lines, rng)
    yield "indented", [("    " + line if line.strip() else line) for line in lines]
    yield "blocks", blocks(lines, rng, 8)
    yield "quotes", quotes(lines, rng, words)
    yield "new_text", [" ".join(rng.choice(words) for _ in range(12)) for _ in range(60)]


def main(files):
    ids.clear()
    common.clear()
    texts = {}
    for f in files or [os.path.join(ROOT, f) for f in FILES]:
        with open(f, encoding="utf-8") as h:
            texts[os.path.basename(f)] = h.read().split("\n")[:MOST_LINES]
    for lines in texts.values():
        for w in re.findall(r"[^\W\d_]+", "\n".join(lines)):
            common[w] = common.get(w, 0) + 1
    words = [w for lines in texts.values() for w in re.findall(r"[A-Za-z]{2,}", "\n".join(lines))]
    head = tokens("You are a careful assistant. The user wants a file changed and given back.\n")
    ask = tokens("\n```\n\nPlease change it as described and give the result back.")
    for f, lines in texts.items():
        rng = random.Random(f)
        source = head + tokens(f"File {f}:\n\n```\n" + "\n".join(lines)) + ask + [END] + tokens("\n") + tokens("assistant\n\n")
        for kind, new in cases(f, lines, rng, words):
            reply = tokens("Here is the file with the change:\n\n```\n" + "\n".join(new) + "\n```\n\nThat is all.") + [END]
            print(f"{kind} {len(source)} {len(source) + len(reply)}")
            print(*source, *reply)


if __name__ == "__main__":
    main(sys.argv[1:])
