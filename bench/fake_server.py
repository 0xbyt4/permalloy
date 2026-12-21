"""A tiny OpenAI-compatible chat server with known speeds, for testing bench.py without a model.

    python3 -I bench/fake_server.py [--port 8099] [--prompt-tok-s 2000] [--generate-tok-s 100]

It counts one token per word, sleeps as long as a server with the given speeds would take, and streams
made-up words. With `tools` in the request it answers with one call of the first tool, sent whole at the
end as openmx sends tool calls. `POST /tokenize` counts the words of `content`, unless `no_tokenize`. Its prefix cache works as openmx's: a prompt's tokens that equal the start of an
earlier request's tokens (its prompt and its reply, the reply as a client sends it back) are cached and cost
no prompt time; one token is always read. With `drafts` it adds llama-server's `timings` draft counters to
the last chunk; with `timings` it adds openmx's own clock (prompt_n, prompt_ms, predicted_n, predicted_ms)
there too; with `reasoning_tokens` it streams that many words of `reasoning_content` before the reply;
with `slots` it keeps only the last that many requests' tokens for its cache.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def words(text):
    return str(text or "").split()


def message_tokens(m):
    """A message as tokens: its role, then the words of its reasoning, its content and its tool calls."""
    out = [f"<{m.get('role')}>"] + words(m.get("reasoning_content")) + words(m.get("content"))
    for call in m.get("tool_calls") or []:
        f = call.get("function") or {}
        out += [f"<call:{f.get('name')}>"] + words(f.get("arguments"))
    return out


def prompt_tokens(messages):
    """The prompt: every message, then the assistant's opening (as a chat template's generation prompt)."""
    out = []
    for m in messages:
        out += message_tokens(m)
    return out + ["<assistant>"]


def shared(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _event(self, obj):
        data = obj if isinstance(obj, str) else json.dumps(obj)
        self.wfile.write(f"data: {data}\n\n".encode())
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": "fake-model", "object": "model"}]})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        cfg = self.server.cfg
        if self.path not in ("/v1/chat/completions", "/tokenize"):
            return self._json(404, {"error": {"message": "not found"}})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if self.path == "/tokenize":
            if cfg.get("no_tokenize"):
                return self._json(404, {"error": {"message": "not found"}})
            return self._json(200, {"tokens": list(range(len(words(body.get("content")))))})
        if cfg.get("key") and self.headers.get("Authorization") != f"Bearer {cfg['key']}":
            return self._json(401, {"error": {"message": "bad key"}})
        messages = body["messages"]
        ids = prompt_tokens(messages)
        prompt = len(ids)
        with self.server.lock:
            cached = min(prompt - 1, max((shared(ids, k) for k in self.server.kept), default=0))
            self.server.requests.append(body)
        limit = int(body.get("max_tokens", 16))
        thought = min(limit, cfg["reasoning_tokens"])
        made = min(limit - thought, cfg["reply_tokens"])
        tools = bool(body.get("tools"))
        tool_name = tools and body["tools"][0]["function"]["name"]
        include_usage = (body.get("stream_options") or {}).get("include_usage", False)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        head = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": "fake-model"}

        def chunk(delta, finish=None):
            self._event({**head, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

        chunk({"role": "assistant", "content": ""})
        started = time.perf_counter()
        time.sleep((prompt - cached) / cfg["prompt_tok_s"])
        read = time.perf_counter()
        reply = {"role": "assistant", "reasoning_content": "", "content": ""}
        for i in range(thought):
            time.sleep(1 / cfg["generate_tok_s"])
            reply["reasoning_content"] += f"r{i} "
            chunk({"reasoning_content": f"r{i} "})
        made_words = []
        for i in range(made):
            time.sleep(1 / cfg["generate_tok_s"])
            made_words.append(f"w{i}")
            if not tools:
                reply["content"] += f"w{i} "
                chunk({"content": f"w{i} "})
        if tools:
            args = json.dumps({"path": "shop/inventory.py", "content": " ".join(made_words)})
            call = {"index": 0, "id": "call_0", "type": "function", "function": {"name": tool_name, "arguments": args}}
            reply["tool_calls"] = [call]
            chunk({"tool_calls": [call]})
        # What the cache keeps: the prompt, then the reply as a client sends it back (its role is the prompt's
        # last token already).
        with self.server.lock:
            self.server.kept.append(ids + message_tokens(reply)[1:])
            # With `slots`, it keeps the last few only: a request evicts the oldest.
            if cfg.get("slots"):
                del self.server.kept[: -cfg["slots"]]
        made += thought
        finish = "length" if made == limit else ("tool_calls" if tools else "stop")
        last = {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
        if cfg.get("timings"):
            done = time.perf_counter()
            last["timings"] = {
                "cache_n": cached,
                "prompt_n": prompt - cached,
                "prompt_ms": round((read - started) * 1000, 3),
                "predicted_n": made,
                "predicted_ms": round((done - read) * 1000, 3),
            }
        if cfg.get("drafts"):
            # As llama-server reports drafts: half of them accepted.
            last.setdefault("timings", {}).update({"predicted_n": made, "draft_n": made, "draft_n_accepted": made // 2})
        self._event(last)
        if include_usage and not cfg.get("no_usage"):
            usage = {
                "prompt_tokens": prompt,
                "completion_tokens": made,
                "total_tokens": prompt + made,
                "prompt_tokens_details": {"cached_tokens": cached},
            }
            self._event({**head, "choices": [], "usage": usage})
        self._event("[DONE]")


def serve(
    port=0,
    prompt_tok_s=2000.0,
    generate_tok_s=100.0,
    reply_tokens=40,
    key=None,
    no_usage=False,
    drafts=False,
    reasoning_tokens=0,
    timings=False,
    no_tokenize=False,
    slots=None,
):
    """Start the server on a thread. Return it; `server.server_address[1]` is the port."""
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.cfg = {
        "prompt_tok_s": prompt_tok_s,
        "generate_tok_s": generate_tok_s,
        "reply_tokens": reply_tokens,
        "key": key,
        "no_usage": no_usage,
        "drafts": drafts,
        "reasoning_tokens": reasoning_tokens,
        "timings": timings,
        "slots": slots,
        "no_tokenize": no_tokenize,
    }
    server.lock = threading.Lock()
    server.kept = []
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--prompt-tok-s", type=float, default=2000.0)
    p.add_argument("--generate-tok-s", type=float, default=100.0)
    p.add_argument("--reply-tokens", type=int, default=40)
    a = p.parse_args()
    s = serve(a.port, a.prompt_tok_s, a.generate_tok_s, a.reply_tokens)
    print(f"fake server on http://127.0.0.1:{s.server_address[1]}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        s.shutdown()
