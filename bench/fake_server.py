"""A tiny OpenAI-compatible chat server with known speeds, for testing bench.py without a model.

    python3 -I bench/fake_server.py [--port 8099] [--prompt-tok-s 2000] [--generate-tok-s 100]

It counts one token per word, sleeps as long as a server with the given speeds would take, and streams
made-up words. With `tools` in the request it answers with one call of the first tool, sent whole at the
end as permalloy sends tool calls. `POST /tokenize` is there unless `no_tokenize` (see below). Its prefix cache
works as permalloy's: a prompt's tokens that equal the start of an
earlier request's tokens (its prompt and its reply, the reply as a client sends it back) are cached and cost
no prompt time; one token is always read. With `drafts` it adds llama-server's `timings` draft counters to
the last chunk; with `timings` it adds permalloy's own clock (prompt_n, prompt_ms, predicted_n, predicted_ms)
there too; with `reasoning_tokens` it streams that many words of `reasoning_content` before the reply;
with `slots` it keeps only the last that many requests' tokens for its cache.

It also offers llama-server's `/tokenize`, `/detokenize` and `/completion`, as permalloy does. Its tokenizer gives each word an id,
and with `parse_special` it splits control tokens (`<|...|>`, `<think>`, `<tool_call>` and their ends) off as
words of their own. `/completion` reads ids, caches them as the chat path does, and streams one id a chunk: the
thought's words, then `</think>`, then the reply's words, as the first parameter of a call of the first tool
(`<tool_call>`, `<function=...>`, `<parameter=...>` ... `</tool_call>`) when the prompt has a tools block, then `<|im_end|>` as the stop token if it fits the limit. Its last chunk carries `timings`.
"""

import argparse
import json
import re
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


CONTROL = re.compile(r"(<\|[a-z_]+\|>|</?think>|</?tool_call>)")


def tokenize(text, special, vocab):
    """Ids of `text`, one a word, new words getting the next id. With `special`, control tokens are words of their own."""
    parts = CONTROL.split(text) if special else [text]
    out = []
    for i, part in enumerate(parts):
        for word in [part] if special and i % 2 else part.split():
            out.append(vocab.setdefault(word, len(vocab)))
    return out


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
        if self.server.clock is not time:
            # A comment to an event stream's reader: when this event was sent, by the test's clock.
            self.wfile.write(f": at {self.server.clock.perf_counter()!r}\n".encode())
        self.wfile.write(f"data: {data}\n\n".encode())
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": "fake-model", "object": "model"}]})
        self._json(404, {"error": {"message": "not found"}})

    def tokenize(self, body):
        with self.server.lock:
            ids = tokenize(body.get("content", ""), body.get("parse_special", True), self.server.vocab)
        self._json(200, {"tokens": ids})

    def detokenize(self, body):
        """The ids' words, one a line: a call's tags and values then read as the Qwen4 format lays them out."""
        with self.server.lock:
            word = {v: k for k, v in self.server.vocab.items()}
            if not all(isinstance(i, int) and i in word for i in body.get("tokens", [])):
                return self._json(400, {"error": {"message": "not a token id"}})
            text = "\n".join(word[i] for i in body["tokens"])
        self._json(200, {"content": text})

    def completion(self, body):
        cfg = self.server.cfg
        ids = body["prompt"]
        with self.server.lock:
            cached = min(len(ids) - 1, max((shared(ids, k) for k in self.server.ids_kept), default=0))
            self.server.requests.append(body)
            tools = self.server.vocab.get("<tools>") in ids
            word = {v: k for k, v in self.server.vocab.items()}
            prompt_text = " ".join(word.get(i, "") for i in ids)

            def vid(w):
                return self.server.vocab.setdefault(w, len(self.server.vocab))

            reply = [vid(f"r{i}") for i in range(cfg["reasoning_tokens"])] + [vid("</think>")]
            made = [vid(f"w{i}") for i in range(cfg["reply_tokens"])]
            if tools:
                # A call of the first tool, its first parameter holding the words, in the Qwen4 format.
                name = re.search(r'"name": "([^"]+)"', prompt_text)
                param = re.search(r'"properties": \{"([^"]+)"', prompt_text)
                head = ["<tool_call>", f"<function={name.group(1) if name else 'tool'}>", f"<parameter={param.group(1) if param else 'value'}>"]
                reply += [vid(w) for w in head] + made + [vid(w) for w in ("</parameter>", "</function>", "</tool_call>")]
            else:
                reply += made
            stop = vid("<|im_end|>")
        limit = int(body.get("n_predict", -1))
        if limit < 0:
            limit = len(reply) + 1
        reply = reply[:limit]
        ended = len(reply) < limit
        if ended:
            reply.append(stop)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        started = self.server.clock.perf_counter()
        self.server.clock.sleep((len(ids) - cached) / cfg["prompt_tok_s"])
        read = self.server.clock.perf_counter()
        for token in reply:
            self.server.clock.sleep(1 / cfg["generate_tok_s"])
            self._event({"tokens": [token], "content": "", "stop": False})
        with self.server.lock:
            self.server.ids_kept.append(ids + reply)
        done = self.server.clock.perf_counter()
        timings = {
            "cache_n": cached,
            "prompt_n": len(ids) - cached,
            "prompt_ms": round((read - started) * 1000, 3),
            "predicted_n": len(reply),
            "predicted_ms": round((done - read) * 1000, 3),
        }
        if cfg.get("drafts"):
            timings.update({"draft_n": len(reply), "draft_n_accepted": len(reply) // 2})
        last = {"tokens": [], "content": "", "stop": True, "stop_type": "eos" if ended else "limit", "tokens_evaluated": len(ids), "timings": timings}
        self._event(last)

    def do_POST(self):
        cfg = self.server.cfg
        if self.path in ("/tokenize", "/detokenize", "/completion"):
            if self.path == "/tokenize" and cfg.get("no_tokenize"):
                return self._json(404, {"error": {"message": "not found"}})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            return {"/tokenize": self.tokenize, "/detokenize": self.detokenize, "/completion": self.completion}[self.path](body)
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": {"message": "not found"}})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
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
        started = self.server.clock.perf_counter()
        self.server.clock.sleep((prompt - cached) / cfg["prompt_tok_s"])
        read = self.server.clock.perf_counter()
        reply = {"role": "assistant", "reasoning_content": "", "content": ""}
        for i in range(thought):
            self.server.clock.sleep(1 / cfg["generate_tok_s"])
            reply["reasoning_content"] += f"r{i} "
            chunk({"reasoning_content": f"r{i} "})
        made_words = []
        for i in range(made):
            self.server.clock.sleep(1 / cfg["generate_tok_s"])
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
            done = self.server.clock.perf_counter()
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
    clock=time,
    slots=None,
):
    """Start the server on a thread. Return it; `server.server_address[1]` is the port. `clock`: what stands for the
    time module's perf_counter and sleep; with one of a test's own, each event is preceded by its time."""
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
    server.clock = clock
    server.lock = threading.Lock()
    server.kept = []
    server.ids_kept = []
    server.vocab = {}
    server.requests = []
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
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
