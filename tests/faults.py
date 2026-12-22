"""What a client gets when the GPU fails in the middle of a reply, at its end, or never answers, and that the request
after it is as if nothing had been: against a bench build started with the faults it names (OPENMX_FAIL).

    OPENMX_FAIL=2:4,4:end,6:hang,8:0,10:3,12:3 ./out/openmx-bench <model> --slots 1 --port <port> 2><log>
    python3 -I tests/faults.py <port> <log>

The first request to the server must be this script's.
"""

import http.client
import json
import re
import sys

port, log = int(sys.argv[1]), sys.argv[2]
failures = 0
sent = 0
PROMPT = "Tides rise and fall twice a day on most coasts. The cause is"
MAX = 48


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)


def post(path, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, r.read().decode()


def events(text):
    return [line[6:] for line in text.split("\n") if line.startswith("data: ")]


def complete(prompt):
    """The ids a streamed /completion sent, and its last event."""
    global sent
    sent += 1
    status, text = post("/completion", {"prompt": prompt, "n_predict": MAX, "temperature": 0, "stream": True, "cache_prompt": True})
    assert status == 200, (status, text)
    got = [json.loads(e) for e in events(text)]
    return [t for e in got if "error" not in e and not e["stop"] for t in e["tokens"]], got[-1]


def chat(stream):
    global sent
    sent += 1
    return post("/v1/chat/completions", {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": MAX, "temperature": 0, "stream": stream})


def fault_at(request):
    """How many tokens the slot held when the named request's forward was made to fail."""
    with open(log, errors="replace") as f:
        found = re.findall(r"fault: request (\d+) at (\d+) tokens", f.read())
    return next(int(n) for r, n in found if int(r) == request)


ids = json.loads(post("/tokenize", {"content": PROMPT})[1])["tokens"]
want, last = complete(ids)
check("the reply without a fault", len(want) == MAX and last.get("stop") is True, last)

for name, message in (("in the middle", "GpuCommandFailed"), ("at the end", "GpuCommandFailed"), ("that never ends", "GpuTimeout"), ("at the first token", "GpuCommandFailed")):
    got, last = complete(ids)
    check(f"a forward {name}: the stream ends in the error", last.get("error", {}).get("message") == message, last)
    check(f"a forward {name}: what came before it is the reply's start", got == want[: len(got)] and 0 < len(got) < MAX, got)
    if name != "at the end":
        # The token the forward runs was picked before it.
        check(f"a forward {name}: nothing of it was sent, all before it was", len(got) == fault_at(sent) - len(ids) + 1, len(got))
    got, last = complete(ids)
    check(f"a forward {name}: the next reply is whole", got == want and last.get("stop") is True, (got, last))

for stream in (False, True):
    for _ in range(2):
        status, text = chat(stream)
        failed = sent % 2 == 0
        if not stream:
            check(f"chat, request {sent}: " + ("500" if failed else "200"), status == (500 if failed else 200), text)
            check(f"chat, request {sent}: no part of the reply beside an error", ("choices" in json.loads(text)) != failed, text)
        else:
            all_events = events(text)
            check(f"chat stream, request {sent}: " + ("ends in the error" if failed else "ends whole"), ("error" in json.loads(all_events[-1])) if failed else all_events[-1] == "[DONE]", all_events[-1])
            check(f"chat stream, request {sent}: finish_reason", ('"finish_reason":"' in text) != failed)

print("faults:", "all passed" if failures == 0 else f"{failures} FAILED")
sys.exit(failures != 0)
