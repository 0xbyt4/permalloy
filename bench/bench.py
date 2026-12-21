"""Measure prompt read speed and generation speed of a running OpenAI-compatible chat server.

    python3 -I bench/bench.py --url http://127.0.0.1:8080 [--runs 3] [--out result.json]

The tool uses only the Python standard library. It sends five public workloads (prose, code, a tool-call
rewrite that copies a file, a long context, and a mixed turn that thinks, explains and calls a tool) and
writes one JSON result. A sixth workload, `turns`, measures how much of a first turn the server's prefix cache
serves in the second. Run `--help` for every option and
read bench/README.md for the method.
"""

import argparse
import hashlib
import http.client
import json
import os
import platform
import random
import statistics
import sys
import time
import urllib.parse

VERSION = 1

# ---------------------------------------------------------------------------------------------------------------
# Workloads. Every prompt is written for this tool and may be published with it.

PROSE = (
    "Write a short story of about 400 words. A woman keeps a lighthouse on a small island and repairs "
    "clocks for the people on the mainland. One winter night a clock arrives that runs backwards. "
    "Tell the story in the past tense, with dialogue, and end it with the clock running forwards again."
)

CODE = (
    "Write a Python module that implements a least-recently-used cache as a class `LRUCache` with the "
    "methods `get(key)`, `put(key, value)` and `__len__`. The capacity is set in the constructor. Use "
    "`collections.OrderedDict`. Add type hints and docstrings. After the class, write unit tests with the "
    "`unittest` module that cover eviction order, updates of existing keys and a capacity of one."
)

# The file the copy workload asks the model to write back. Answering it means repeating most of this text,
# which is the case that copy drafting (repeating spans of the prompt) speeds up.
INVENTORY = '''"""A small in-memory inventory for a shop."""

from dataclasses import dataclass, field


@dataclass
class Item:
    sku: str
    name: str
    price_cents: int
    quantity: int = 0


@dataclass
class Inventory:
    items: dict[str, Item] = field(default_factory=dict)

    def add_item(self, item: Item) -> None:
        if item.sku in self.items:
            raise ValueError(f"duplicate sku: {item.sku}")
        self.items[item.sku] = item

    def remove_item(self, sku: str) -> Item:
        try:
            return self.items.pop(sku)
        except KeyError:
            raise KeyError(f"unknown sku: {sku}") from None

    def restock(self, sku: str, count: int) -> int:
        if count <= 0:
            raise ValueError("count must be positive")
        item = self.items[sku]
        item.quantity += count
        return item.quantity

    def sell(self, sku: str, count: int) -> int:
        item = self.items[sku]
        if count > item.quantity:
            raise ValueError(f"only {item.quantity} of {sku} left")
        item.quantity -= count
        return item.price_cents * count

    def total_value_cents(self) -> int:
        return sum(item.price_cents * item.quantity for item in self.items.values())

    def low_stock(self, threshold: int = 5) -> list[Item]:
        return sorted(
            (item for item in self.items.values() if item.quantity < threshold),
            key=lambda item: item.quantity,
        )
'''

COPY = (
    "Here is the file `shop/inventory.py`:\n\n```python\n" + INVENTORY + "```\n\n"
    "Rename the method `total_value_cents` to `stock_value_cents`. Do not change anything else. "
    "Write the complete new file with the `write_file` tool."
)

WRITE_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write text to a file, replacing its contents.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path of the file to write."},
                "content": {"type": "string", "description": "The complete new contents of the file."},
            },
            "required": ["path", "content"],
        },
    },
}

# The file the mixed workload asks the model to fix: one bug (the window drops its last element).
STATS = '''"""Moving averages for a sensor log."""


def moving_average(values: list[float], window: int) -> list[float]:
    """The mean of each run of `window` consecutive values, in order."""
    if window <= 0:
        raise ValueError("window must be positive")
    if window > len(values):
        return []
    averages = []
    for start in range(len(values) - window):
        chunk = values[start : start + window]
        averages.append(sum(chunk) / window)
    return averages


def peaks(values: list[float]) -> list[int]:
    """Indexes of the values that are larger than both neighbours."""
    return [i for i in range(1, len(values) - 1) if values[i - 1] < values[i] > values[i + 1]]
'''

MIXED = (
    "The file `sensors/stats.py` is below. A test fails: `moving_average([1, 2, 3], 1)` returns `[1.0, 2.0]` "
    "instead of `[1.0, 2.0, 3.0]`.\n\n```python\n" + STATS + "```\n\n"
    "Find the cause. Explain it in at most three sentences. Then write the complete fixed file with the "
    "`write_file` tool. Change nothing else."
)

CITIES = ["Avalon", "Brightwater", "Cobalt Bay", "Dunmore", "Eastfield", "Fairhaven", "Glenrock", "Harbor Point"]
GOODS = ["copper wire", "glass jars", "wool blankets", "lamp oil", "rope", "nails", "flour", "candles", "paper"]


def ledger(records, rng):
    """A shipping ledger of `records` invented entries drawn from `rng`."""
    lines = ["Shipping ledger of the Northern Freight Company (an invented company)."]
    for n in range(1, records + 1):
        lines.append(
            f"Entry {n}: {rng.randint(2, 90)} crates of {rng.choice(GOODS)} left {rng.choice(CITIES)} for "
            f"{rng.choice(CITIES)} on day {rng.randint(1, 365)}, carried by wagon {rng.randint(100, 999)}."
        )
    return "\n".join(lines)


def long_document(records, seed):
    """A shipping ledger of `records` invented entries, the same for the same seed, and one question about it."""
    rng = random.Random(seed)
    text = ledger(records, rng)
    target = rng.randint(1, records)
    question = f"\n\nIn the ledger above, which goods does entry {target} list, and how many crates? Answer in one sentence."
    return text + question


def with_context(content, records, seed):
    """`content` after a ledger of `records` entries that the task does not need: the same task at a longer context."""
    if records == 0:
        return content
    return ledger(records, random.Random(seed)) + "\n\nThe ledger above is background only; ignore it.\n\n" + content


def workloads(long_records, seed, context_records=0):
    """The workloads: name, messages, extra request fields, the token limit of the reply and, for some, whether the
    model should think (`thinking`; `--thinking` overrides it). With `context_records`, prose, code, copy and mixed
    put a ledger of that many entries before their task, so their replies are generated at a longer context."""
    def ask(content):
        return [{"role": "user", "content": with_context(content, context_records, seed)}]

    return [
        {"name": "prose", "messages": ask(PROSE), "extra": {}, "max_tokens": 512},
        {"name": "code", "messages": ask(CODE), "extra": {}, "max_tokens": 768},
        {
            "name": "copy",
            "messages": ask(COPY),
            "extra": {"tools": [WRITE_FILE_TOOL]},
            "max_tokens": 1536,
        },
        {
            "name": "long",
            "messages": [{"role": "user", "content": long_document(long_records, seed)}],
            "extra": {},
            "max_tokens": 128,
        },
        {
            "name": "turns",
            "messages": [{"role": "user", "content": MIXED}],
            "extra": {"tools": [WRITE_FILE_TOOL]},
            "max_tokens": 3072,
            "thinking": True,
            "turns": True,
        },
        {
            "name": "mixed",
            "messages": ask(MIXED),
            "extra": {"tools": [WRITE_FILE_TOOL]},
            "max_tokens": 3072,
            "thinking": True,
        },
    ]


# ---------------------------------------------------------------------------------------------------------------
# One streamed request.


class ServerError(Exception):
    pass


class Endpoint:
    def __init__(self, url, api_key=None, timeout=1800):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"not an http(s) URL: {url}")
        self.https = parts.scheme == "https"
        self.host = parts.hostname
        self.port = parts.port or (443 if self.https else 80)
        base = parts.path.rstrip("/")
        # Accept both http://host:port and http://host:port/v1.
        self.prefix = base[: -len("/v1")] if base.endswith("/v1") else base
        self.api_key = api_key
        self.timeout = timeout

    def _connect(self):
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=self.timeout)

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def models(self):
        conn = self._connect()
        try:
            conn.request("GET", self.prefix + "/v1/models", headers=self._headers())
            r = conn.getresponse()
            body = r.read()
            if r.status != 200:
                raise ServerError(f"GET /v1/models: HTTP {r.status}: {body[:200]!r}")
            return [m.get("id") for m in json.loads(body).get("data", [])]
        finally:
            conn.close()

    def stream_chat(self, body):
        """Send one streamed chat request. Return the times (seconds after the send) and the reply's facts."""
        conn = self._connect()
        try:
            start = time.perf_counter()
            conn.request("POST", self.prefix + "/v1/chat/completions", json.dumps(body), self._headers())
            r = conn.getresponse()
            if r.status != 200:
                raise ServerError(f"POST /v1/chat/completions: HTTP {r.status}: {r.read()[:300]!r}")
            first = None
            usage = None
            timings = None
            finish = None
            text_chars = 0
            tool_calls = 0
            # The reply as a message a client would send back next turn.
            reasoning, content, calls = [], [], {}
            for raw in r:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise ServerError(f"error in the stream: {chunk['error']}")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                # llama.cpp-style servers add a `timings` object; openmx sends one in the last chunk.
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    visible = 0
                    for key in ("content", "reasoning_content", "reasoning"):
                        if isinstance(delta.get(key), str):
                            visible += len(delta[key])
                            (content if key == "content" else reasoning).append(delta[key])
                    for call in delta.get("tool_calls") or []:
                        tool_calls += 1 if call.get("id") else 0
                        f = call.get("function") or {}
                        visible += len(f.get("arguments") or "")
                        # Streamed calls come in pieces by index: the first names the call, the rest add arguments.
                        c = calls.setdefault(call.get("index", 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                        c["id"] = call.get("id") or c["id"]
                        c["function"]["name"] += f.get("name") or ""
                        c["function"]["arguments"] += f.get("arguments") or ""
                    if visible and first is None:
                        first = time.perf_counter() - start
                    text_chars += visible
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
            end = time.perf_counter() - start
        finally:
            conn.close()
        return {
            "first_output_s": first,
            "total_s": end,
            "usage": usage,
            "timings": timings,
            "finish_reason": finish,
            "output_chars": text_chars,
            "tool_calls": tool_calls,
            "message": {
                "role": "assistant",
                "content": "".join(content) or None,
                "reasoning_content": "".join(reasoning) or None,
                "tool_calls": [calls[i] for i in sorted(calls)] or None,
            },
        }

    def post_json(self, path, body):
        conn = self._connect()
        try:
            conn.request("POST", self.prefix + path, json.dumps(body), self._headers())
            r = conn.getresponse()
            data = r.read()
            if r.status != 200:
                raise ServerError(f"POST {path}: HTTP {r.status}: {data[:300]!r}")
            return json.loads(data)
        finally:
            conn.close()

    def stream_completion(self, body):
        """Send one streamed llama-server `/completion` request over token ids. Return the times and the reply's ids."""
        conn = self._connect()
        try:
            start = time.perf_counter()
            conn.request("POST", self.prefix + "/completion", json.dumps(body), self._headers())
            r = conn.getresponse()
            if r.status != 200:
                raise ServerError(f"POST /completion: HTTP {r.status}: {r.read()[:300]!r}")
            first = None
            last = None
            ids = []
            for raw in r:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                chunk = json.loads(line[5:].strip())
                if "error" in chunk:
                    raise ServerError(f"error in the stream: {chunk['error']}")
                if chunk.get("stop"):
                    last = chunk
                    ids += chunk.get("tokens") or []
                    break
                if chunk.get("tokens"):
                    if first is None:
                        first = time.perf_counter() - start
                    ids += chunk["tokens"]
            end = time.perf_counter() - start
        finally:
            conn.close()
        if last is None:
            raise ServerError("POST /completion: the stream ended without its last chunk")
        return {"first_output_s": first, "total_s": end, "ids": ids, "last": last}


# ---------------------------------------------------------------------------------------------------------------
# A client that keeps token ids: `/completion`. The client renders the Qwen4 chat protocol itself, as the
# engine's own renderer (src/chat.zig) does: scaffolding with control tokens recognized, message data without,
# each segment tokenized on its own by the server's `/tokenize`.


def _strip(text):
    return text.strip()


def _arguments(value):
    """A tool call's arguments as ordered (key, value) pairs: a JSON string, an object or a list of objects."""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        value = json.loads(value)
    if isinstance(value, dict):
        return list(value.items())
    if isinstance(value, list) and all(isinstance(x, dict) for x in value):
        return [pair for item in value for pair in item.items()]
    raise ValueError("tool call arguments must be a JSON object")


def _dumps(value):
    return json.dumps(value, ensure_ascii=False)


def _content(value):
    """A message's text parts. Images are not supported here."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    out = []
    for part in value:
        if isinstance(part, str):
            out.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            out.append(part.get("text") or "")
        else:
            raise ValueError("only text content can be rendered for --endpoint completion")
    return out


def _reorder_tool_results(messages):
    """Each run of tool messages in the order of the preceding assistant's tool_calls, as src/chat.zig orders them."""
    out = list(messages)
    calls = []
    i = 0
    while i < len(out):
        if out[i].get("role") == "assistant":
            calls = [c.get("id") for c in out[i].get("tool_calls") or []]
        if out[i].get("role") != "tool":
            i += 1
            continue
        end = i
        while end < len(out) and out[end].get("role") == "tool":
            end += 1
        ids = [m.get("tool_call_id") or m.get("id") for m in out[i:end]]
        if all(x is not None and x in calls for x in ids):
            out[i:end] = sorted(out[i:end], key=lambda m: calls.index(m.get("tool_call_id") or m.get("id")))
        i = end
    return out


def render_segments(messages, tools, effort, opening=True):
    """The prompt as (text, control tokens recognized) segments: the effort and tools turn (with `opening`), the
    messages, then the generation prompt. A port of `Renderer.render` in src/chat.zig."""
    segs = []

    def sp(text):
        if text:
            segs.append((text, True))

    def dt(text):
        if text:
            segs.append((text, False))

    if opening:
        sp("<|im_start|>system\n")
        dt(f"Reasoning effort is set to {effort}.")
        if tools:
            sp("\n\n")
            sp(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            )
            for t in tools:
                wrapped = isinstance(t, dict) and "function" in t
                if wrapped and t.get("type") == "function":
                    dt(_dumps(t))
                else:
                    dt('{"type": "function", "function": ' + _dumps(t["function"] if wrapped else t) + "}")
                sp("\n")
            sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
            sp("<tool_call>\n")
            dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
            sp("</tool_call>")
        sp("<|im_end|>\n")
    for m in _reorder_tool_results(messages):
        role = "system" if m.get("role") == "developer" else m.get("role")
        if role in ("system", "user"):
            sp(f"<|im_start|>{role}\n")
            for text in _content(m.get("content")):
                dt(text)
            sp("<|im_end|>\n")
        elif role == "tool":
            sp("<|im_start|>tool\n")
            for text in _content(m.get("content")):
                dt(text)
            sp("\n<|im_end|>\n")
        elif role == "assistant":
            sp("<|im_start|>assistant\n")
            block = _content(m.get("content"))
            for k in range(len(block)):
                block[k] = block[k].lstrip()
                if block[k]:
                    break
            for k in reversed(range(len(block))):
                block[k] = block[k].rstrip()
                if block[k]:
                    break
            reasoning = m.get("reasoning_content")
            if reasoning is None:
                reasoning = m.get("reasoning")
            sp("<think>")
            dt(_strip(reasoning if isinstance(reasoning, str) else "".join(_content(reasoning))))
            sp("</think>")
            for text in block:
                dt(text)
            for call in m.get("tool_calls") or []:
                f = call.get("function") if isinstance(call.get("function"), dict) else call
                body = f"<function={f.get('name') or ''}>\n"
                for key, value in _arguments(f.get("arguments")):
                    body += f"<parameter={key}>\n{value if isinstance(value, str) else _dumps(value)}\n</parameter>\n"
                body += "</function>\n"
                sp("<tool_call>\n")
                dt(body)
                sp("</tool_call>")
            sp("<|im_end|>")
            sp("\n")
        else:
            raise ValueError(f"a message with role {m.get('role')!r} cannot be rendered")
    sp("<|im_start|>assistant\n")
    sp("<think>")
    if effort == "off":
        sp("</think>")
    return segs


def effort_of(body):
    """The effort level the server would read from a chat request's `enable_thinking` (src/api.zig `effortOf`)."""
    kwargs = body.get("chat_template_kwargs") or {}
    thinking = body.get("enable_thinking", kwargs.get("enable_thinking", True))
    return "high" if thinking else "off"


class CompletionClient:
    """Sends chat request bodies the way a client that keeps token ids does: rendered to ids here, then `/completion`. Its replies have
    the facts `Endpoint.stream_chat` gives, plus the prompt's and the reply's ids."""

    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.cache = {}

    def tokens(self, text, special):
        key = (text, special)
        if key not in self.cache:
            self.cache[key] = self.endpoint.post_json("/tokenize", {"content": text, "parse_special": special})["tokens"]
        return self.cache[key]

    def ids(self, segments):
        out = []
        for text, special in segments:
            out += self.tokens(text, special)
        return out

    def stream_chat(self, body, prompt_ids=None):
        if prompt_ids is None:
            prompt_ids = self.ids(render_segments(body["messages"], body.get("tools") or [], effort_of(body)))
        request = {"prompt": prompt_ids, "n_predict": body["max_tokens"], "stream": True}
        for key in ("seed", "temperature", "top_p", "top_k", "samplers"):
            if key in body:
                request[key] = body[key]
        r = self.endpoint.stream_completion(request)
        last = r["last"]
        timings = last.get("timings") if isinstance(last.get("timings"), dict) else None
        ended = last.get("stop_type") == "eos"
        reply = r["ids"]
        call = self.tokens("<tool_call>", True)
        calls = sum(1 for i in range(len(reply)) if reply[i : i + len(call)] == call) if len(call) == 1 else 0
        made = len(reply) - (1 if ended and reply else 0)
        cached = (timings or {}).get("cache_n", 0)
        return {
            "first_output_s": r["first_output_s"],
            "total_s": r["total_s"],
            "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": made, "prompt_tokens_details": {"cached_tokens": cached}},
            "timings": timings,
            "finish_reason": ("tool_calls" if calls else "stop") if ended else "length",
            "output_chars": None,
            "tool_calls": calls,
            # Only what the next turn needs: the ids go back as they came, and each call gets the tool's answer.
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": None}] * calls or None},
            "prompt_ids": prompt_ids,
            "reply_ids": reply,
            "ended": ended,
        }

    def next_turn(self, first, body, tail):
        """Turn 2 of `turns` as an id client sends it: turn 1's prompt and reply ids as they were, the end of the
        reply's turn, then `tail` (the tool's answer) and the generation prompt."""
        segs = ([] if first["ended"] else [("<|im_end|>", True)]) + [("\n", True)]
        segs += render_segments(tail, [], effort_of(body), opening=False)
        return self.stream_chat(body, first["prompt_ids"] + first["reply_ids"] + self.ids(segs))


# ---------------------------------------------------------------------------------------------------------------
# The measurement.


def tag_for(base, workload, run, phase):
    """A short tag put in front of every prompt, different for each request, so no prefix cache can serve it."""
    return hashlib.sha256(f"{base}/{workload}/{run}/{phase}".encode()).hexdigest()[:16]


def sampling(args):
    """The sampling fields to send: each option that is not None. A field not sent leaves the server's default."""
    fields = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "samplers": args.samplers}
    return {k: v for k, v in fields.items() if v is not None}


def request_body(w, tag, model, seed, max_tokens, sample, thinking):
    messages = [{"role": "system", "content": f"Request {tag}. You are a helpful assistant."}] + w["messages"]
    body = {
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "seed": seed,
        **sample,
    }
    if model:
        body["model"] = model
    if thinking is None:
        thinking = w.get("thinking")
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    body.update(w["extra"])
    return body


DRAFT_KEYS = ("draft_n", "draft_n_accepted", "draft_repeat_n", "draft_repeat_n_accepted")


def draft_counters(reply):
    """The draft counters a server reports for one reply, from `usage` or `timings`; empty if it reports none."""
    found = {}
    for source in (reply["timings"] or {}, reply["usage"] or {}):
        for key in DRAFT_KEYS:
            if isinstance(source.get(key), (int, float)) and key not in found:
                found[key] = source[key]
    return found


def server_rate(timings, n_key, ms_key):
    """A rate the server measured itself (tokens per second), from its `timings`; None if it sent none."""
    t = timings or {}
    n, ms = t.get(n_key), t.get(ms_key)
    if isinstance(n, (int, float)) and isinstance(ms, (int, float)) and ms > 0 and n > 0:
        return round(n * 1000 / ms, 2)
    return None


def measure(endpoint, w, run, args, log):
    """One run of one workload: a prompt-only request, then the full request. See bench/README.md."""
    probe = endpoint.stream_chat(
        request_body(w, tag_for(args.tag, w["name"], run, "probe"), args.model, args.seed, 1, sampling(args), args.thinking)
    )
    full = endpoint.stream_chat(
        request_body(w, tag_for(args.tag, w["name"], run, "full"), args.model, args.seed, w["max_tokens"], sampling(args), args.thinking)
    )
    pu = probe["usage"] or {}
    fu = full["usage"] or {}
    prompt_tokens = pu.get("prompt_tokens")
    cached = ((pu.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    completion = fu.get("completion_tokens")
    result = {
        "run": run,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "prompt_s": round(probe["total_s"], 4),
        "prompt_tok_s": None,
        "completion_tokens": completion,
        "total_s": round(full["total_s"], 4),
        "first_output_s": None if full["first_output_s"] is None else round(full["first_output_s"], 4),
        "generate_s": None,
        "generate_tok_s": None,
        "generate_note": None,
        "finish_reason": full["finish_reason"],
        "tool_calls": full["tool_calls"],
        "output_chars": full["output_chars"],
        # The server's own clock: generation from its first token on, and the probe's prompt reading.
        "server_generate_tok_s": server_rate(full["timings"], "predicted_n", "predicted_ms"),
        "server_prompt_tok_s": server_rate(probe["timings"], "prompt_n", "prompt_ms"),
    }
    if prompt_tokens is not None and probe["total_s"] > 0:
        result["prompt_tok_s"] = round((prompt_tokens - cached) / probe["total_s"], 2)
    # The probe paid for the prompt and its own reply token(s); the rest of the full request is generation.
    generate_s = full["total_s"] - probe["total_s"]
    generated = None if completion is None else completion - (pu.get("completion_tokens") or 0)
    if generated and generated > 0 and generate_s > 0:
        result["generate_s"] = round(generate_s, 4)
        # The generation time is the difference of two requests' times. When it is shorter than the prompt time,
        # the run-to-run spread of the prompt time is a large part of it, and the rate is not reliable.
        if generate_s >= probe["total_s"]:
            result["generate_tok_s"] = round(generated / generate_s, 2)
        else:
            result["generate_note"] = "short reply: generation took less time than the prompt; rate not reported"
    drafts = draft_counters(full)
    if drafts:
        result["drafts"] = drafts
        if drafts.get("draft_n"):
            result["draft_accept_rate"] = round(drafts.get("draft_n_accepted", 0) / drafts["draft_n"], 4)
    if not full["usage"] or not probe["usage"]:
        log(f"warning: {w['name']} run {run}: the server sent no usage; token rates are null")
    # A prefix cache may still serve the few template tokens before the tag; more than that means a stale result.
    if prompt_tokens and cached > prompt_tokens // 10:
        log(f"warning: {w['name']} run {run}: {cached} of {prompt_tokens} prompt tokens came from a cache")
    return result


TOOL_RESULT = "The file was written. The test passes now."


def next_turn(messages, reply, keep_reasoning):
    """The messages of the next turn: these, the reply as a client sends it back, and the tool's answer to it."""
    sent = {k: v for k, v in reply.items() if v is not None}
    if not keep_reasoning:
        sent.pop("reasoning_content", None)
    sent.setdefault("content", "")
    out = list(messages) + [sent]
    for call in reply.get("tool_calls") or []:
        out.append({"role": "tool", "tool_call_id": call.get("id"), "content": TOOL_RESULT})
    if not reply.get("tool_calls"):
        out.append({"role": "user", "content": "Thank you."})
    return out


def measure_turns(endpoint, w, run, args, log):
    """One run of the two-turn workload: turn 1 in full, then turn 2's prompt (1 token asked). See bench/README.md."""
    first_body = request_body(w, tag_for(args.tag, w["name"], run, "turn1"), args.model, args.seed, w["max_tokens"], sampling(args), args.thinking)
    first = endpoint.stream_chat(first_body)
    second_body = dict(first_body)
    second_body["messages"] = next_turn(first_body["messages"], first["message"], not args.drop_reasoning)
    second_body["max_tokens"] = 1
    if isinstance(endpoint, CompletionClient):
        # The ids go back as they came: the tool's answer (or the user's thanks) is all that is rendered anew.
        tail = second_body["messages"][len(first_body["messages"]) + 1 :]
        second = endpoint.next_turn(first, second_body, tail)
    else:
        second = endpoint.stream_chat(second_body)
    fu = first["usage"] or {}
    su = second["usage"] or {}
    p1, c1 = fu.get("prompt_tokens"), fu.get("completion_tokens")
    p2 = su.get("prompt_tokens")
    k2 = (su.get("prompt_tokens_details") or {}).get("cached_tokens")
    result = {
        "run": run,
        "turn1_prompt_tokens": p1,
        "turn1_completion_tokens": c1,
        "turn1_finish_reason": first["finish_reason"],
        "turn1_tool_calls": first["tool_calls"],
        "turn2_prompt_tokens": p2,
        "turn2_cached_tokens": k2,
        "turn2_prompt_s": round(second["total_s"], 4),
        "reusable_tokens": None,
        "reuse_share": None,
        "turn2_reread_tokens": None,
    }
    if None not in (p1, c1, k2):
        # The ideal: all of turn 1 (its prompt and its reply) comes from the cache in turn 2.
        reusable = p1 + c1
        result["reusable_tokens"] = reusable
        result["reuse_share"] = round(min(k2, reusable) / reusable, 4) if reusable else None
        result["turn2_reread_tokens"] = max(0, reusable - k2)
    else:
        log(f"warning: {w['name']} run {run}: the server sent no usage or no cached_tokens; reuse is null")
    return result


def summary(runs):
    out = {}
    if runs and "reuse_share" in runs[0]:
        keys = ["reuse_share", "turn2_reread_tokens", "turn2_prompt_s"]
    else:
        keys = ["prompt_tok_s", "generate_tok_s", "server_prompt_tok_s", "server_generate_tok_s", "first_output_s", "completion_tokens"]
    if any("draft_accept_rate" in r for r in runs):
        keys.append("draft_accept_rate")
    for key in keys:
        values = [r[key] for r in runs if r.get(key) is not None]
        out[key] = {
            "median": round(statistics.median(values), 2) if values else None,
            "min": round(min(values), 2) if values else None,
            "max": round(max(values), 2) if values else None,
        }
    return out


def temperature_arg(text):
    """A temperature, or None for 'server'."""
    if text == "server":
        return None
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number or 'server': {text}") from None
    if value < 0:
        raise argparse.ArgumentTypeError("a temperature cannot be negative")
    return value


def top_p_arg(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text}") from None
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("top_p must be above 0 and at most 1")
    return value


def samplers_arg(text):
    names = [n.strip() for n in text.split(",")]
    if not all(names):
        raise argparse.ArgumentTypeError("samplers: give names separated by commas, e.g. top_p,top_k,temperature")
    return names


def top_k_arg(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text}") from None
    if value < 0:
        raise argparse.ArgumentTypeError("top_k cannot be negative")
    return value


def parse_args(argv):
    p = argparse.ArgumentParser(description="Measure an OpenAI-compatible chat server's prompt and generation speed.")
    p.add_argument("--url", default="http://127.0.0.1:8080", help="server base URL (default %(default)s)")
    p.add_argument("--model", default=None, help="model name to send (default: the first one /v1/models lists)")
    p.add_argument("--runs", type=int, default=3, help="measured runs per workload (default %(default)s)")
    p.add_argument("--warmup", type=int, default=1, help="unmeasured short requests before the runs (default %(default)s)")
    p.add_argument(
        "--workloads", default="prose,code,copy,long,mixed",
        help="comma-separated subset; 'turns' runs only when named (default %(default)s)",
    )
    p.add_argument("--seed", type=int, default=1, help="sampling seed sent with every request (default %(default)s)")
    p.add_argument(
        "--temperature",
        type=temperature_arg,
        default=0.0,
        help="sampling temperature, or 'server' to send none and use the server's default (default %(default)s)",
    )
    p.add_argument("--top-p", type=top_p_arg, default=None, help="top_p to send (default: none, the server's own)")
    p.add_argument("--top-k", type=top_k_arg, default=None, help="top_k to send (default: none, the server's own)")
    p.add_argument(
        "--samplers",
        type=samplers_arg,
        default=None,
        help="comma-separated llama-server sampler chain to send, e.g. top_p,top_k,temperature (default: none)",
    )
    p.add_argument("--long-records", type=int, default=400, help="ledger entries in the long workload (default %(default)s)")
    p.add_argument(
        "--context-records",
        type=int,
        default=0,
        help="ledger entries put before the prose, code, copy and mixed tasks, to measure at a longer context "
        "(about 120 characters an entry; default %(default)s: none)",
    )
    p.add_argument(
        "--thinking",
        choices=["on", "off", "server"],
        default="server",
        help="send chat_template_kwargs.enable_thinking, or leave the server's default (default %(default)s)",
    )
    p.add_argument(
        "--drop-reasoning",
        action="store_true",
        help="in the turns workload, send turn 1's reply back without its reasoning_content, as some clients do",
    )
    p.add_argument(
        "--endpoint",
        choices=["chat", "completion"],
        default="chat",
        help="chat: /v1/chat/completions; completion: render the Qwen4 chat protocol here, tokenize it with the "
        "server's /tokenize and send the ids to /completion (default %(default)s)",
    )
    p.add_argument("--tag", default=None, help="base of the per-request prompt tags (default: the current time)")
    p.add_argument("--api-key-env", default=None, help="name of an environment variable that holds a bearer token")
    p.add_argument("--timeout", type=float, default=1800, help="seconds to wait for one request (default %(default)s)")
    p.add_argument("--out", default=None, help="write the JSON result here instead of standard output")
    p.add_argument(
        "--compare",
        nargs=2,
        metavar=("A.json", "B.json"),
        default=None,
        help="print two results side by side and exit; sends no request",
    )
    args = p.parse_args(argv)
    args.thinking = {"on": True, "off": False, "server": None}[args.thinking]
    if args.runs < 1:
        p.error("--runs must be at least 1")
    if args.context_records < 0:
        p.error("--context-records must be 0 or more")
    if args.endpoint == "completion" and args.drop_reasoning:
        p.error("--drop-reasoning needs --endpoint chat: /completion sends turn 1's ids back as they came")
    if args.tag is None:
        args.tag = str(time.time_ns())
    return args


COMPARED = ("prompt_tok_s", "generate_tok_s", "server_generate_tok_s", "draft_accept_rate", "reuse_share", "turn2_prompt_s")


def compare(path_a, path_b, out):
    """Prints, for each workload in both results, the median and range of each rate in A and B, and B / A."""
    results = []
    for path in (path_a, path_b):
        with open(path) as f:
            results.append(json.load(f))
    a, b = results
    for name, r, path in (("A", a, path_a), ("B", b, path_b)):
        out(f"{name}: {path}: model {r.get('model')}, {r.get('runs')} runs, started {r.get('started')}, tag {r.get('tag')}")
    settings = ("seed", "temperature", "top_p", "top_k", "samplers", "thinking")
    if [a.get(k) for k in settings] != [b.get(k) for k in settings]:
        out("note: the two results were made with different --seed, --temperature, --top-p, --top-k, --samplers or --thinking")
    if a.get("endpoint", "chat") != b.get("endpoint", "chat"):
        out(f"note: A used the {a.get('endpoint', 'chat')} endpoint, B the {b.get('endpoint', 'chat')} one; their sampling paths differ")
    # The prompt's length changes the rates themselves: a longer context makes every step slower.
    size = {"context_records": 0, "long_records": None}
    differ = [k for k, missing in size.items() if a.get(k, missing) != b.get(k, missing)]
    if differ:
        shown = ", ".join(f"--{k.replace('_', '-')} {a.get(k, size[k])} vs {b.get(k, size[k])}" for k in differ)
        out(f"warning: the two results were made at different context lengths ({shown}); their rates are not comparable")
    out("")
    out(f"{'workload':9} {'rate':21} {'A median [min-max]':>24} {'B median [min-max]':>24} {'B/A':>6}  ranges")

    def cell(s):
        if not s or s.get("median") is None:
            return "-"
        return f"{s['median']:g} [{s['min']:g}-{s['max']:g}]"

    shared = [w for w in a.get("workloads", {}) if w in b.get("workloads", {})]
    for w in shared:
        sa, sb = a["workloads"][w]["summary"], b["workloads"][w]["summary"]
        for key in COMPARED:
            x, y = sa.get(key), sb.get(key)
            if not (x or {}).get("median") and not (y or {}).get("median"):
                continue
            ratio, ranges = "-", ""
            if x and y and x.get("median") and y.get("median") is not None:
                ratio = f"{y['median'] / x['median']:.2f}"
                # Overlapping ranges: the difference is within the run-to-run spread.
                ranges = "overlap" if x["min"] <= y["max"] and y["min"] <= x["max"] else "apart"
            out(f"{w:9} {key:21} {cell(x):>24} {cell(y):>24} {ratio:>6}  {ranges}")
    only = sorted(set(a.get("workloads", {})) ^ set(b.get("workloads", {})))
    if only:
        out(f"\nin one result only: {', '.join(only)}")
    return 0


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)

    def log(text):
        print(text, file=sys.stderr, flush=True)

    if args.compare:
        try:
            return compare(args.compare[0], args.compare[1], print)
        except (OSError, ValueError, KeyError, TypeError) as e:
            log(f"error: cannot compare: {e}")
            return 2

    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            log(f"error: the environment variable {args.api_key_env} is empty")
            return 2
    endpoint = Endpoint(args.url, api_key, args.timeout)
    # Every request goes through `client`; `endpoint` alone lists the models.
    client = CompletionClient(endpoint) if args.endpoint == "completion" else endpoint
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        if args.model is None:
            listed = endpoint.models()
            args.model = listed[0] if listed else None
        chosen = args.workloads.split(",")
        all_workloads = {w["name"]: w for w in workloads(args.long_records, args.seed, args.context_records)}
        unknown = [n for n in chosen if n not in all_workloads]
        if unknown:
            log(f"error: unknown workloads: {', '.join(unknown)} (known: {', '.join(all_workloads)})")
            return 2
        warm = {"name": "warmup", "messages": [{"role": "user", "content": "Say hello."}], "extra": {}, "max_tokens": 8}
        for i in range(args.warmup):
            client.stream_chat(
                request_body(warm, tag_for(args.tag, "warmup", i, "full"), args.model, args.seed, 8, sampling(args), args.thinking)
            )
        results = {}
        for name in chosen:
            runs = []
            for run in range(args.runs):
                w = all_workloads[name]
                if w.get("turns"):
                    r = measure_turns(client, w, run, args, log)
                    log(
                        f"{name:6} run {run}: turn 2 read {r['turn2_cached_tokens']} of {r['reusable_tokens']} reusable "
                        f"tokens from the cache (share {r['reuse_share']}), prompt time {r['turn2_prompt_s']} s"
                    )
                else:
                    r = measure(client, w, run, args, log)
                    log(
                        f"{name:6} run {run}: prompt {r['prompt_tokens']} tok at {r['prompt_tok_s']} tok/s, "
                        f"reply {r['completion_tokens']} tok at {r['generate_tok_s']} tok/s ({r['finish_reason']})"
                    )
                runs.append(r)
            results[name] = {"runs": runs, "summary": summary(runs)}
    except (OSError, ServerError, ValueError) as e:
        log(f"error: {e}")
        return 1

    result = {
        "tool": "openmx-bench",
        "version": VERSION,
        "url": args.url,
        "model": args.model,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "samplers": args.samplers,
        "thinking": args.thinking,
        "drop_reasoning": args.drop_reasoning,
        "endpoint": args.endpoint,
        "tag": args.tag,
        "runs": args.runs,
        "long_records": args.long_records,
        "context_records": args.context_records,
        "client": {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system()},
        "started": started,
        "workloads": results,
    }
    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
