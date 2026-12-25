"""The chat endpoint end to end, against a running permalloy server.

    python3 -I tests/api.py <port> <context tokens the server was started with> <the server's log>
    python3 -I tests/api.py <port> --undrafted <the first run's log>

The first run keeps some of its replies beside the log. The second, against a server started with --no-mtp, asks for them
again: the drafts must not have changed them. One server at a time, as two models need twice the memory.
"""

import base64
import http.client
import json
import re
import struct
import sys
import time
import zlib

port, log = int(sys.argv[1]), sys.argv[3]
kept = log + ".replies.json"
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)


def request(method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    conn.request(method, path, body if isinstance(body, (bytes, type(None))) else json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, json.loads(r.read())


def chat(**body):
    status, r = request("POST", "/v1/chat/completions", body)
    assert status == 200, (status, r)
    return r


if sys.argv[2] == "--undrafted":
    for name, body, message, tokens in json.load(open(kept)):
        r = chat(**body)
        now = r["choices"][0]["message"], r["usage"]["completion_tokens"]
        check(f"drafts change no reply ({name})", now == (message, tokens), (now, message, tokens))
    print(f"{failures} failed")
    sys.exit(failures > 0)
ctx = int(sys.argv[2])
replies = []  # what the server without drafts is asked again: a name, the request, its message and its token count


def keep(name, body, r):
    replies.append((name, body, r["choices"][0]["message"], r["usage"]["completion_tokens"]))


def stream(**body):
    """The chunks of a streamed reply, and whether it ended in [DONE]."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    conn.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)), {"Content-Type": "application/json"})
    r = conn.getresponse()
    assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream", r.status
    events = [line[6:] for line in r.read().decode().split("\n") if line.startswith("data: ")]
    return [json.loads(e) for e in events if e != "[DONE]"], events[-1] == "[DONE]"


def user(text):
    return {"role": "user", "content": text}


SUM = [user("What is 17 * 23? Answer with just the number.")]

status, r = request("GET", "/health")
check("health", status == 200 and r["status"] == "ok" and isinstance(r["images"], bool), r)
status, r = request("GET", "/v1/models")
check("models", status == 200 and len(r["data"]) == 1 and r["data"][0]["id"], r)
status, r = request("GET", "/v1/nothing")
check("unknown path is a 404 with an error body", status == 404 and "message" in r["error"], r)
status, r = request("POST", "/v1/chat/completions", b"{not json")
check("malformed JSON is a 400", status == 400 and r["error"]["type"] == "invalid_request_error", r)

# Non-stream, with the reasoning split from the answer.
first = chat(messages=SUM, temperature=0, max_tokens=400)
m, u = first["choices"][0]["message"], first["usage"]
check("non-stream answer", m["content"] == "391" and first["choices"][0]["finish_reason"] == "stop", m)
check("reasoning is split out", m.get("reasoning_content") and "<think>" not in m["content"] + m["reasoning_content"], m)
check("usage adds up", u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] and u["completion_tokens"] > 0, u)

# The same request streamed: same text, and the prompt comes from the cache.
chunks, done = stream(messages=SUM, temperature=0, max_tokens=400, stream_options={"include_usage": True})
deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
text = "".join(d.get("content") or "" for d in deltas)
thought = "".join(d.get("reasoning_content") or "" for d in deltas)
check("stream ends in [DONE]", done)
check("stream opens with the role", deltas[0].get("role") == "assistant", deltas[0])
check("streamed text equals the non-stream reply", (text, thought) == (m["content"], m["reasoning_content"]), (text, thought))
check("stream's last choice carries the finish reason", [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1] == "stop")
usage = chunks[-1].get("usage")
check("stream usage chunk", usage and not chunks[-1]["choices"] and usage["completion_tokens"] == u["completion_tokens"], chunks[-1])
check("a repeated prompt is cached", usage and usage["prompt_tokens_details"]["cached_tokens"] == u["prompt_tokens"] - 1, usage)

# Turn 2 of the conversation resumes from turn 1's prompt.
second = chat(messages=SUM + [{"role": "assistant", "content": m["content"]}, user("And plus 9?")], temperature=0, max_tokens=400)
check("turn 2 answer", "400" in second["choices"][0]["message"]["content"], second["choices"][0]["message"])
cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
check("turn 2 reuses turn 1's prompt", cached >= u["prompt_tokens"] - 1, second["usage"])

# Thinking off.
off = chat(messages=SUM, temperature=0, max_tokens=50, reasoning_effort="off")["choices"][0]["message"]
check("effort off: no reasoning", off["content"] == "391" and "reasoning_content" not in off, off)
off = chat(messages=SUM, temperature=0, max_tokens=50, chat_template_kwargs={"enable_thinking": False})["choices"][0]["message"]
check("enable_thinking false: no reasoning", off["content"] == "391" and "reasoning_content" not in off, off)

# Limits and stops.
r = chat(messages=[user("Count from 1 to 30, comma separated.")], temperature=0, max_tokens=12, reasoning_effort="off")
check("max_tokens ends with length", r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 12, r)
r = chat(messages=[user("Count from 1 to 30, comma separated.")], temperature=0, max_tokens=200, reasoning_effort="off", stop=[" 7,", "never"])
c = r["choices"][0]
check("stop sequence cuts the content", c["finish_reason"] == "stop" and c["message"]["content"].endswith("6,") and " 7" not in c["message"]["content"], c)
chunks, _ = stream(messages=[user("Count from 1 to 30, comma separated.")], temperature=0, max_tokens=200, reasoning_effort="off", stop=" 7,")
text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
check("streamed stop sequence never shows", text == c["message"]["content"], text)

# Sampling: a seed fixes the reply.
a, b = (chat(messages=[user("Write one sentence about the sea.")], seed=7, temperature=1.5, max_tokens=40, reasoning_effort="off") for _ in range(2))
check("a seed is reproducible", a["choices"][0]["message"] == b["choices"][0]["message"], (a["choices"][0], b["choices"][0]))
c = chat(messages=[user("Write one sentence about the sea.")], seed=8, temperature=1.5, max_tokens=40, reasoning_effort="off")
check("another seed differs", a["choices"][0]["message"] != c["choices"][0]["message"])

# At temperature 0 a repeat gives the same reply. The first time reads the whole prompt, in one chunk; from the second on
# only its end is read, in other forwards, whose sums differ in the last bits: so the later ones are held against each other.
for i, ask in enumerate(("Write a short story about a lighthouse keeper.", "Write a Python class for a bank account, with tests.")):
    body = dict(messages=[user(ask)], temperature=0, max_tokens=250, reasoning_effort="off")
    keep(f"250 tokens, {i}", body, chat(**body))
    once, again = (chat(**body)["choices"][0]["message"] for _ in range(2))
    check(f"the same request gives the same reply again ({i})", once == again, (once, again))

# Log-probabilities.
r = chat(messages=SUM, temperature=0, max_tokens=6, logprobs=True, top_logprobs=3, reasoning_effort="off")
lp = r["choices"][0]["logprobs"]["content"]
check(
    "logprobs",
    len(lp) == r["usage"]["completion_tokens"]
    and all(len(e["top_logprobs"]) == 3 and e["logprob"] <= 0 and e["top_logprobs"][0]["logprob"] >= e["top_logprobs"][1]["logprob"] for e in lp)
    and "".join(e["token"] for e in lp).strip() == r["choices"][0]["message"]["content"]
    and all(bytes(e["bytes"]).decode() == e["token"] for e in lp),
    r["choices"][0],
)

# A tool call, typed by the schema, and its round trip.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "units": {"type": "string", "enum": ["c", "f"]},
                    "hourly": {"type": "boolean"},
                },
                "required": ["city", "days"],
            },
        },
    }
]
ASK = [user("What will the weather be in Paris over the next 3 days? Use the tool, in celsius, with hourly detail.")]
r = chat(messages=ASK, tools=TOOLS, temperature=0, max_tokens=600)
c, asked = r["choices"][0], r["usage"]["prompt_tokens"]
calls = c["message"].get("tool_calls") or []
args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
check("tool call", c["finish_reason"] == "tool_calls" and len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and calls[0]["type"] == "function", c)
check("tool arguments typed by the schema", args == {"city": "Paris", "days": 3, "units": "c", "hourly": True}, args)
chat(messages=SUM, temperature=0, max_tokens=50, reasoning_effort="off")  # an unrelated request in between
chunks, _ = stream(messages=ASK, tools=TOOLS, temperature=0, max_tokens=600, stream_options={"include_usage": True})
check("a side request does not evict a conversation", chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == asked - 1, chunks[-1])
streamed = [t for ch in chunks if ch["choices"] for t in ch["choices"][0]["delta"].get("tool_calls") or []]
check(
    "streamed tool call",
    len(streamed) == 1 and streamed[0]["index"] == 0 and streamed[0]["function"] == calls[0]["function"] and chunks[-2]["choices"][0]["finish_reason"] == "tool_calls",
    streamed,
)
if calls:
    result = {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"forecast": "sunny, 25 C, all three days"})}
    r = chat(messages=ASK + [c["message"], result], tools=TOOLS, temperature=0, max_tokens=600)
    check("tool result round trip", "25" in r["choices"][0]["message"]["content"] and not r["choices"][0]["message"].get("tool_calls"), r["choices"][0])
    check("the round trip resumes from the cache", r["usage"]["prompt_tokens_details"]["cached_tokens"] >= asked - 1, r["usage"])
r = chat(messages=ASK, tools=TOOLS, tool_choice="none", temperature=0, max_tokens=300)
check("tool_choice none: no call", not r["choices"][0]["message"].get("tool_calls"), r["choices"][0])
BOTH = [user("Use the tool to get the 2 day weather for Paris and for Rome, both at once.")]
many = chat(messages=BOTH, tools=TOOLS, temperature=0, max_tokens=600)["choices"][0]["message"].get("tool_calls") or []
one = chat(messages=BOTH, tools=TOOLS, temperature=0, max_tokens=600, parallel_tool_calls=False)["choices"][0]
check("parallel tool calls, and one at a time on request", len(many) == 2 and len(one["message"]["tool_calls"]) == 1 and one["finish_reason"] == "tool_calls", (many, one))

# What the engine does not do is refused, not ignored.
for name, extra in (("n > 1", {"n": 2}), ("JSON mode", {"response_format": {"type": "json_object"}})):
    status, r = request("POST", "/v1/chat/completions", dict(messages=SUM, **extra))
    check(f"{name} is refused", status == 400 and r["error"]["type"] == "invalid_request_error", r)

# A client that hangs up frees the engine: the next request does not wait out the abandoned reply.
conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
conn.request("POST", "/v1/chat/completions", json.dumps({"messages": [user("Write a 3000 word essay on rivers.")], "stream": True, "max_tokens": 4000}), {"Content-Type": "application/json"})
resp = conn.getresponse()
for _ in range(20):
    resp.readline()
resp.close()
conn.close()
t0 = time.time()
r = chat(messages=SUM, temperature=0, max_tokens=50, reasoning_effort="off")
check("cancel on disconnect frees the engine", time.time() - t0 < 10 and r["choices"][0]["message"]["content"] == "391", f"{time.time() - t0:.1f} s")

# Long prompts resume from the marks the cache keeps: 256 tokens before the last prompt's end (or up to a block of
# 64 earlier, where the recurrence can leave its state) for another question under the same context, every 8,192
# tokens for prompts that part ways earlier. A resumed reply is the fresh one.
def filled(text):
    r = chat(messages=[user(text)], temperature=0, max_tokens=30, reasoning_effort="off")
    return r["choices"][0]["message"]["content"], r["usage"]["prompt_tokens_details"]["cached_tokens"], r["usage"]["prompt_tokens"]


FILL = "word " * 9000
fresh = filled(FILL + "\nReply with exactly: alpha")
other = filled(FILL + "\nReply with exactly: beta")
far = filled("word " * 8500 + "other " * 600 + "\nReply with exactly: gamma")
again = filled(FILL + "\nReply with exactly: alpha")
check("another question under a long context resumes near its end", fresh[1] == 0 and fresh[2] - 257 - 63 <= other[1] <= fresh[2] - 257, (fresh, other))
check("prompts that part ways earlier resume from a periodic mark", (far[1], again[1]) == (8192, 8192), (far, again))
check("a resumed reply equals the fresh one", "alpha" in fresh[0] and "beta" in other[0] and "gamma" in far[0] and again[0] == fresh[0], (fresh, other, far, again))

# The MTP head drafts the tokens after the next and one forward checks them: a reply comes sooner, never different.
# Most drafts come where the text is predictable.
for name, text, bar in [("counting", "Count from 1 to 150, separated by commas.", 0.8), ("code", "Write a Python function that checks whether a string is a palindrome, with a docstring and three tests.", 0.5)]:
    ask = dict(messages=[user(text)], temperature=0, max_tokens=300, reasoning_effort="off")
    keep(name, ask, chat(**ask))
    came, made = map(int, re.findall(r"(\d+) of (\d+) drafts came", open(log).read())[-1])
    check(f"drafts come ({name})", made > 50 and came >= bar * made, f"{came} of {made}")

# Images: a picture's rows stand where its token stood, and what it shows is part of what the cache matches.
def quadrants(colors, w=448, h=320):
    """A PNG of four quadrants in the colours given: the top two, then the bottom two."""
    raw = b"".join(b"\0" + b"".join(bytes(colors[y * 2 // h * 2 + x * 2 // w]) for x in range(w)) for y in range(h))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def picture_ask(picture, mime="image/png"):
    url = picture if isinstance(picture, str) else f"data:{mime};base64," + base64.b64encode(picture).decode()
    text = "Name the colours of the four quadrants: top-left, top-right, bottom-left, bottom-right. Four words."
    content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]
    return dict(messages=[{"role": "user", "content": content}], temperature=0, max_tokens=40, reasoning_effort="off")


def look(picture, **kind):
    return request("POST", "/v1/chat/completions", picture_ask(picture, **kind))


def colours(r):
    return re.findall("red|green|blue|yellow", r["choices"][0]["message"]["content"].lower())


RED, GREEN, BLUE, YELLOW = (220, 30, 30), (30, 170, 60), (30, 60, 220), (240, 210, 40)
status, r = look(quadrants([RED, GREEN, BLUE, YELLOW]))
if status == 400 and "vision tower" in r["error"]["message"]:
    check("an image without a vision tower is a 400", True)
else:
    seen = r["usage"]["prompt_tokens"] if status == 200 else 0
    check("an image question", status == 200 and colours(r) == ["red", "green", "blue", "yellow"] and seen > 14 * 10, r)
    _, again = look(quadrants([RED, GREEN, BLUE, YELLOW]))
    check("the same image comes from the cache", again["usage"]["prompt_tokens_details"]["cached_tokens"] == seen - 1 and colours(again) == colours(r), again)
    _, other = look(quadrants([BLUE, YELLOW, GREEN, RED]))
    check("another image in its place does not", other["usage"]["prompt_tokens_details"]["cached_tokens"] < 8 and colours(other) == ["blue", "yellow", "green", "red"], other)
    keep("image", picture_ask(quadrants([BLUE, YELLOW, GREEN, RED])), other)
for name, picture in (("a picture that does not decode", b"not a picture"), ("an image to fetch", "https://example.com/picture.png")):
    status, r = look(picture)
    check(f"{name} is a 400", status == 400 and r["error"]["type"] == "invalid_request_error", r)

# A prompt over the context is refused, not truncated; a reply that reaches the context's end stops there.
status, r = request("POST", "/v1/chat/completions", {"messages": [user("word " * (ctx + 100))]})
check("over-context prompt is a 400", status == 400 and r["error"]["code"] == "context_length_exceeded", r)
r = chat(messages=[user("word " * (ctx - 30))], temperature=0, max_tokens=1000, reasoning_effort="off")
check("a reply stops at the context's end", r["choices"][0]["finish_reason"] == "length" and r["usage"]["total_tokens"] == ctx, r["usage"])

json.dump(replies, open(kept, "w"))
sys.exit(failures != 0)
