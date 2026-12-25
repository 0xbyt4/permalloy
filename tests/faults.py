"""What a client gets when the GPU fails in the middle of a reply, at its end, or never answers, that the request after
it is as if nothing had been, and that the server ends itself when the GPU fails again and again: against a bench build
started with the faults this script names (PERMALLOY_FAIL). An injected failure also overwrites the conversation's state,
as a real one may.

    python3 -I tests/faults.py --faults              the value of PERMALLOY_FAIL
    PERMALLOY_FAIL=<that> ./out/permalloy-bench <model> --slots 2 --port <port> [--profile exact] 2><log>
    python3 -I tests/faults.py <port> <log>

The first request to the server must be this script's. The server is gone after it.
"""

import http.client
import json
import re
import sys
import time

PROMPT = "Tides rise and fall twice a day on most coasts. The cause is"
OTHER = "A lighthouse needs a lamp, a lens and somebody who"
MAX = 48
KINDS = (("in the middle", "4", "GpuCommandFailed"), ("at the end", "end", "GpuCommandFailed"), ("that never ends", "hang", "GpuTimeout"), ("at the first token", "0", "GpuCommandFailed"))
TEMPERATURES = (0, 1)
ENDS = 5  # api.GpuFailures.most
STATUS = 75  # api.GpuFailures.status


def plan():
    """The requests that fail, by their number, and how: what the calls below come to."""
    faults, n = {}, 2  # The other conversation's, twice.
    for _ in TEMPERATURES:
        n += 2
        for _, at, _ in KINDS:
            faults[n + 1] = at
            n += 2
        n += 1  # The other conversation's again.
    for _ in range(2):
        faults[n + 1] = "3"
        n += 2
    for i in range(ENDS):
        faults[n + 1 + i] = "2"
    return faults


FAULTS = plan()
if sys.argv[1:] == ["--faults"]:
    print(",".join(f"{r}:{at}" for r, at in FAULTS.items()))
    sys.exit(0)

port, log = int(sys.argv[1]), sys.argv[2]
failures = 0
sent = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + str(detail) if detail != '' and not ok else ''}", flush=True)


def post(path, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, r.read().decode()


def events(text):
    return [line[6:] for line in text.split("\n") if line.startswith("data: ")]


def complete(prompt, temperature, slot=0):
    """The ids a streamed /completion sent, and its last event."""
    global sent
    sent += 1
    status, text = post("/completion", {"prompt": prompt, "n_predict": MAX, "temperature": temperature, "top_p": 0.95, "top_k": 20, "samplers": ["top_p", "top_k", "temperature"], "seed": 7, "stream": True, "id_slot": slot})
    assert status == 200, (status, text)
    got = [json.loads(e) for e in events(text)]
    return [t for e in got if "error" not in e and not e["stop"] for t in e["tokens"]], got[-1]


def reused(last):
    return last.get("timings", {}).get("cache_n")


def chat(stream):
    global sent
    sent += 1
    return post("/v1/chat/completions", {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": MAX, "temperature": 0, "stream": stream})


def read_log():
    with open(log, errors="replace") as f:
        return f.read()


def fault_at(request):
    """How many tokens the slot held when the named request's forward was made to fail."""
    return next(int(n) for r, n in re.findall(r"fault: request (\d+) at (\d+) tokens", read_log()) if int(r) == request)


ids = json.loads(post("/tokenize", {"content": PROMPT})[1])["tokens"]
other_ids = json.loads(post("/tokenize", {"content": OTHER})[1])["tokens"]
# Its reply to compare with comes from the cached prompt, as the later ones do: `fast` may round a prompt read in one
# piece otherwise than one whose last token is read alone, and a near tie then goes the other way.
complete(other_ids, 0, slot=1)
other, _ = complete(other_ids, 0, slot=1)

for t in TEMPERATURES:
    want, last = complete(ids, t)
    check(f"T {t}: the reply without a fault", last.get("stop") is True and len(want) > 12, last)
    got, last = complete(ids, t)
    check(f"T {t}: the same request again reuses the prompt and gives the same reply", reused(last) > 0 and got == want, (reused(last), got, want))
    for name, _, message in KINDS:
        name = f"T {t}, a forward {name}"
        got, last = complete(ids, t)
        check(f"{name}: the stream ends in the error", last.get("error", {}).get("message") == message, last)
        check(f"{name}: what came before it is the reply's start", got == want[: len(got)] and 0 < len(got) < MAX, got)
        if "at the end" not in name:
            # The token the forward runs was picked before it.
            check(f"{name}: nothing of it was sent, all before it was", len(got) == fault_at(sent) - len(ids) + 1, len(got))
        got, last = complete(ids, t)
        check(f"{name}: the next request reuses nothing", reused(last) == 0, reused(last))
        check(f"{name}: the next reply is whole", got == want, (got, want))
    got, last = complete(other_ids, 0, slot=1)
    check(f"T {t}: the other conversation kept its tokens and gives its reply", reused(last) > 0 and got == other, (reused(last), got, other))

for stream in (False, True):
    for failed in (True, False):
        status, text = chat(stream)
        name = f"chat{' stream' if stream else ''} {'with' if failed else 'after'} a fault"
        assert (sent in FAULTS) == failed
        if not stream:
            check(f"{name}: " + ("500" if failed else "200"), status == (500 if failed else 200), text)
            check(f"{name}: no part of the reply beside an error", ("choices" in json.loads(text)) != failed, text)
        else:
            last = events(text)[-1]
            check(f"{name}: " + ("ends in the error" if failed else "ends whole"), "error" in json.loads(last) if failed else last == "[DONE]", last)
            check(f"{name}: finish_reason", ('"finish_reason":"' in text) != failed)

for i in range(ENDS):
    got, last = complete(ids, 0)
    check(f"failure {i + 1} of {ENDS} in a row: the client gets its error", "error" in last, last)
time.sleep(1)
try:
    post("/tokenize", {"content": PROMPT})
    check("the server ended itself", False)
except OSError:
    check("the server ended itself", True)
check("it says so, with its exit status", f"the server ends (exit status {STATUS})" in read_log())

print("faults:", "all passed" if failures == 0 else f"{failures} FAILED")
sys.exit(failures != 0)
