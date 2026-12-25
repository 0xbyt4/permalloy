"""What `--conversations` keeps when the server ends at a bad moment: after a request that the GPU failed, and while a client
no longer reads its reply. Starts the bench build itself, five times.

    ./build.sh bench
    python3 -I tests/ending.py <model.gguf> [port]
"""

import http.client
import json
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
MODEL = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8794
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + str(detail) if detail != '' and not ok else ''}", flush=True)


class Server:
    """A server on the conversations in `folder`; `fail` is its PERMALLOY_FAIL."""

    running = None

    def __init__(self, folder, fail):
        self.log = tempfile.TemporaryFile("w+")
        env = os.environ | {"PERMALLOY_FAIL": fail}
        command = [REPO / "out/permalloy-bench", MODEL, "--port", str(PORT), "--slots", "3", "--ctx", "32768", "--no-vision", "--conversations", folder]
        self.process = subprocess.Popen(command, stdout=self.log, stderr=self.log, env=env)
        Server.running = self.process
        while True:
            assert self.process.poll() is None, self.text()
            try:
                if self.ask("GET", "/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.1)

    def ask(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
        conn.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read())

    def run(self, ids, slot):
        """The status, the reply's tokens and how many tokens of the prompt the slot had."""
        status, r = self.ask("POST", "/completion", {"prompt": ids, "n_predict": 24, "temperature": 0, "id_slot": slot})
        return status, r.get("tokens"), r.get("timings", {}).get("cache_n")

    def text(self):
        self.log.seek(0)
        return self.log.read()

    def said(self, slot):
        """What the log says of a conversation, but not of its room."""
        return [l for l in self.text().splitlines() if l.startswith(f"conversation {slot}: ") and "room for" not in l]

    def end(self):
        """Tells it to end: the seconds it takes, and its exit status."""
        start = time.monotonic()
        self.process.send_signal(signal.SIGTERM)
        status = self.process.wait(120)
        return time.monotonic() - start, status


def failed(folder):
    """The fifth request, the second in slot 1, fails, and the server is told to end before another one could clear the slot."""
    s = Server(folder, "5:2")
    text = s.ask("POST", "/tokenize", {"content": (REPO / "docs/API.md").read_text()})[1]["tokens"]
    talks = [text[1000 * i : 1000 * i + 600] for i in range(3)]
    for slot, ids in enumerate(talks):
        ids += s.run(ids, slot)[1]
    s.ask("POST", "/slots/1/save", {})
    file = pathlib.Path(folder, "conversation-1")
    before = file.stat()
    status, _, _ = s.run(talks[1] + text[4000:4020], 1)
    check("the request fails", status == 500, status)
    _, status = s.end()
    check("the server ends with status 0", status == 0, status)
    for slot in (0, 2):
        check(f"conversation {slot} is saved", any("tokens saved" in l for l in s.said(slot)), s.text())
    check("the log says that conversation 1 is not", s.said(1)[-1:] == ["conversation 1: not saved, a request failed in it; its file from before stays"], s.said(1))
    after = file.stat()
    check("its file is the one from before", (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns))
    s = Server(folder, "5:2")
    for slot, ids in enumerate(talks):
        _, _, cached = s.run(ids + [text[5000 + slot]], slot)
        # The reply's last token never ran.
        check(f"the next server goes on with conversation {slot}", cached >= len(ids) - 1, (cached, len(ids)))
    s.process.kill()
    s.process.wait()


def stalled(folder):
    """A client takes nothing of a long streamed reply. The control is a server told to end while nothing runs."""
    s = Server(folder, "")
    ids = s.ask("POST", "/tokenize", {"content": (REPO / "docs/API.md").read_text()})[1]["tokens"][:600]
    s.run(ids, 0)
    idle, _ = s.end()
    s = Server(folder, "")
    client = socket.socket()
    client.connect(("127.0.0.1", PORT))
    # With the 20 likeliest of each token a stream fills the connection within some hundred tokens.
    body = json.dumps({"messages": [{"role": "user", "content": "Write a long story about a lighthouse."}], "stream": True, "max_tokens": 8000, "temperature": 0, "logprobs": True, "top_logprobs": 20}).encode()
    client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (PORT, len(body), body))
    # Far more than the connection holds (about 0.5 MB) would come in this time, and the system moves a few bytes more 5 seconds
    # after it is full.
    time.sleep(15)
    assert "ended by" not in s.text(), "the reply ended before the client held it up"
    took, status = s.end()
    client.close()
    print(f"     the end took {took:.1f} s, without the client {idle:.1f} s")
    check("the client does not hold up the end", took < idle + 4, took)
    check("the server ends with status 0", status == 0, status)
    saved = [int(n) for n in re.findall(r"^conversation \d: (\d+) tokens saved", s.text(), re.M)]
    check("the reply that was cut is saved", len(saved) == 1 and saved[0] > 100, s.text())
    s = Server(folder, "")
    check("the next server takes both conversations up", s.text().count("tokens taken up from disk") == 2, s.text())
    s.process.kill()
    s.process.wait()


for stage in (failed, stalled):
    with tempfile.TemporaryDirectory() as kept:
        try:
            stage(kept)
        finally:
            if Server.running and Server.running.poll() is None:
                Server.running.kill()
                Server.running.wait()
print("ending:", "all passed" if failures == 0 else f"{failures} FAILED")
sys.exit(failures != 0)
