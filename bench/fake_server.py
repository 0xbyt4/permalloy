"""A tiny OpenAI-compatible chat server with known speeds, for testing bench.py without a model.

    python3 -I bench/fake_server.py [--port 8099] [--prompt-tok-s 2000] [--generate-tok-s 100]

It counts one token per word, sleeps as long as a server with the given speeds would take, and streams
made-up words. With `tools` in the request it answers with one `write_file` call, sent whole at the end
as openmx sends tool calls. A request whose messages it has seen before is reported as fully cached and
costs no prompt time. With `drafts` it adds llama-server's `timings` draft counters to the last chunk.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def count_tokens(messages):
    return sum(len(str(m.get("content", "")).split()) for m in messages)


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
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": {"message": "not found"}})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if cfg.get("key") and self.headers.get("Authorization") != f"Bearer {cfg['key']}":
            return self._json(401, {"error": {"message": "bad key"}})
        messages = body["messages"]
        prompt = count_tokens(messages)
        seen_key = json.dumps(messages, sort_keys=True)
        with self.server.lock:
            cached = prompt if seen_key in self.server.seen else 0
            self.server.seen.add(seen_key)
            self.server.requests.append(body)
        limit = int(body.get("max_tokens", 16))
        made = min(limit, cfg["reply_tokens"])
        tools = bool(body.get("tools"))
        include_usage = (body.get("stream_options") or {}).get("include_usage", False)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        head = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": "fake-model"}

        def chunk(delta, finish=None):
            self._event({**head, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

        chunk({"role": "assistant", "content": ""})
        time.sleep((prompt - cached) / cfg["prompt_tok_s"])
        words = []
        for i in range(made):
            time.sleep(1 / cfg["generate_tok_s"])
            words.append(f"w{i}")
            if not tools:
                chunk({"content": f"w{i} "})
        if tools:
            args = json.dumps({"path": "shop/inventory.py", "content": " ".join(words)})
            call = {"index": 0, "id": "call_0", "type": "function", "function": {"name": "write_file", "arguments": args}}
            chunk({"tool_calls": [call]})
        finish = "length" if made == limit else ("tool_calls" if tools else "stop")
        last = {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
        if cfg.get("drafts"):
            # As llama-server reports drafts: half of them accepted.
            last["timings"] = {"predicted_n": made, "draft_n": made, "draft_n_accepted": made // 2}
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


def serve(port=0, prompt_tok_s=2000.0, generate_tok_s=100.0, reply_tokens=40, key=None, no_usage=False, drafts=False):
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
    }
    server.lock = threading.Lock()
    server.seen = set()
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
