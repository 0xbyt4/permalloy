"""Runs bench.py over several named server configurations and prints one table.

    python3 -I bench/sweep.py PLAN.json --out-dir DIR [--dry-run]

A plan is a JSON object:

    {
      "binary": "out/permalloy-bench",
      "model": "/path/to/model-00001-of-00002.gguf",
      "port": 8091,
      "launches": 2,
      "settle_s": 10,
      "bench_args": ["--runs", "4", "--temperature", "1.0", "--workloads", "prose,code,copy,mixed"],
      "server_args": [],
      "configs": [
        {"name": "A", "profile": "fast", "env": {"PERMALLOY_TIMING": "1"}},
        {"name": "B", "profile": "fast", "env": {"PERMALLOY_TIMING": "1", "PERMALLOY_ROWS_ADAPT": "1"}, "bench_args": []}
      ]
    }

Each configuration is started `launches` times, in turn (A B A B), so that a slow period of the machine falls on
all of them. Every launch is a fresh server under sandbox/server.sb with --no-warm and --slots 1.
The runner waits for the model to load, then `settle_s` seconds, runs bench.py, and stops the server.

The server gets only the plan's PERMALLOY_* settings: those in the runner's own environment are dropped.
Before anything starts, the runner looks for each setting's name in the binary and refuses to run if one is
missing, as a build without the setting would ignore it and measure the default.

The table gives, per configuration and workload, the client and the server generation rates as median[min-max]
over every run of every launch. Below it come totals from the server logs (with PERMALLOY_TIMING and the evidence
settings): drafts by phase, PERMALLOY_DRAFTLOG ranks, PERMALLOY_STALLS lines, barriers per decode forward,
PERMALLOY_WIDE_TWIN rows, and prompt token counts.

"command" (optional) replaces the server command line: a list of strings where {binary}, {model}, {profile},
{port}, {model_dir}, {kernels}, {kernels_link} and {user_cache} are filled in. The tests use it to start
bench/fake_server.py.
"""

import argparse
import json
import os
import pathlib
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SETTING = re.compile(r"^PERMALLOY_[A-Z0-9_]+$")


def fail(text):
    print(f"error: {text}", file=sys.stderr, flush=True)
    return 2


def load_plan(path):
    plan = json.loads(pathlib.Path(path).read_text())
    for key in ("binary", "configs"):
        if key not in plan:
            raise ValueError(f"the plan has no `{key}`")
    names = [c.get("name") for c in plan["configs"]]
    if not names or any(not n for n in names) or len(set(names)) != len(names):
        raise ValueError("every configuration needs a name of its own")
    for c in plan["configs"]:
        for key in c.get("env", {}):
            if not SETTING.match(key):
                raise ValueError(f"{c['name']}: `{key}` is not an PERMALLOY_* setting")
    if "command" not in plan and "model" not in plan:
        raise ValueError("the plan has no `model`")
    return plan


def missing_settings(binary, configs):
    """The settings the configurations name that the binary does not contain, by configuration."""
    data = pathlib.Path(binary).read_bytes()
    out = {}
    for c in configs:
        gone = [k for k in c.get("env", {}) if k.encode() not in data]
        if gone:
            out[c["name"]] = gone
    return out


def port_in_use(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def fields(plan):
    binary = pathlib.Path(plan["binary"]).resolve()
    model = pathlib.Path(plan["model"]).resolve() if plan.get("model") else None
    cache = subprocess.run(["getconf", "DARWIN_USER_CACHE_DIR"], capture_output=True, text=True).stdout.strip()
    return {
        "binary": str(binary),
        "model": str(model) if model else "",
        "model_dir": str(model.parent) if model else "",
        "kernels": str((binary.parent / "kernels").resolve()),
        "kernels_link": str(binary.parent / "kernels"),
        "user_cache": str(pathlib.Path(cache).resolve()) if cache else "",
    }


def server_command(plan, config, port, f):
    if "command" in plan:
        filled = {**f, "profile": config.get("profile", "exact"), "port": str(port)}
        return [part.format(**filled) for part in plan["command"]]
    sandbox = str(ROOT / "sandbox" / "server.sb")
    return (
        [
            "sandbox-exec",
            "-f",
            sandbox,
            "-D",
            f"BINARY={f['binary']}",
            "-D",
            f"KERNELS={f['kernels']}",
            "-D",
            f"KERNELS_LINK={f['kernels_link']}",
            "-D",
            f"MODEL_DIR={f['model_dir']}",
            "-D",
            f"USER_CACHE={f['user_cache']}",
            f["binary"],
            f["model"],
            "--profile",
            config.get("profile", "exact"),
            "--no-warm",
            "--port",
            str(port),
            "--slots",
            "1",
        ]
        + plan.get("server_args", [])
        + config.get("server_args", [])
    )


def server_env(config):
    env = {k: v for k, v in os.environ.items() if not SETTING.match(k)}
    env.update({k: str(v) for k, v in config.get("env", {}).items()})
    return env


def wait_ready(proc, port, timeout_s):
    """Until /v1/models answers with the model loaded. False if the server exits or the time runs out."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200 and b"Loading" not in r.read():
                    return True
        except OSError:
            pass
        time.sleep(0.2)
    return False


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def launch(plan, config, index, out_dir, f, log):
    """One launch of `config`: the server, bench.py against it, the server stopped. The bench result's path."""
    port = int(plan.get("port", 8091))
    if port_in_use(port):
        raise RuntimeError(f"port {port} is in use: another server would be measured")
    stem = out_dir / f"{config['name']}_{index + 1}"
    with open(f"{stem}.log", "w") as server_log:
        proc = subprocess.Popen(
            server_command(plan, config, port, f), stdout=server_log, stderr=subprocess.STDOUT, env=server_env(config), cwd=ROOT
        )
    try:
        if not wait_ready(proc, port, float(plan.get("load_timeout_s", 300))):
            raise RuntimeError(f"{config['name']} launch {index + 1}: the server did not come up (see {stem}.log)")
        time.sleep(float(plan.get("settle_s", 10)))
        argv = [sys.executable, "-I", str(HERE / "bench.py"), "--url", f"http://127.0.0.1:{port}", "--out", f"{stem}.json"]
        argv += plan.get("bench_args", []) + config.get("bench_args", [])
        log(f"{config['name']} launch {index + 1}: bench running")
        with open(f"{stem}.bench.log", "w") as bench_log:
            code = subprocess.run(argv, stdout=bench_log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        if code != 0:
            raise RuntimeError(f"{config['name']} launch {index + 1}: bench.py failed (see {stem}.bench.log)")
    finally:
        stop(proc)
    return stem


# ---- the server log's lines ----

REQUEST = re.compile(r"^request \d+: (\d+) prompt tokens \((\d+) cached\)")
PHASE = re.compile(r"^timing drafts by phase: thought (\d+) of (\d+), text (\d+) of (\d+), tool call (\d+) of (\d+)")
BARRIERS = re.compile(r"^timing decode: (\d+) forwards,.* (\d+(?:\.\d+)?) of them behind a barrier")
STALL = re.compile(
    r"^stall (\S+): (\d+) rows, waited ([\d.]+) ms .*page-ins (\d+), swap-ins (\d+), decompressions (\d+); this process's major faults (\d+)"
)


def parse_log(text):
    """Totals of a server log's evidence lines."""
    t = {
        "prompt_tokens": [],
        "phase": [0] * 6,
        "draftlog": {"lines": 0, "missed": 0, "rank1": 0, "rank2": 0, "absent": 0},
        "stalls": {"count": 0, "max_ms": 0.0, "pageins": 0, "swapins": 0, "majflt": 0},
        "barriers": {"forwards": 0, "sum": 0.0},
        "widetwin": {"rows": 0, "same": 0, "kl_sum": 0.0, "kl_max": 0.0},
    }
    for line in text.splitlines():
        if m := REQUEST.match(line):
            t["prompt_tokens"].append(int(m.group(1)))
        elif m := PHASE.match(line):
            t["phase"] = [a + int(b) for a, b in zip(t["phase"], m.groups())]
        elif m := BARRIERS.match(line):
            n = int(m.group(1))
            t["barriers"]["forwards"] += n
            t["barriers"]["sum"] += n * float(m.group(2))
        elif m := STALL.match(line):
            s = t["stalls"]
            s["count"] += 1
            s["max_ms"] = max(s["max_ms"], float(m.group(3)))
            s["pageins"] += int(m.group(4))
            s["swapins"] += int(m.group(5))
            s["majflt"] += int(m.group(7))
        elif line.startswith("draftlog "):
            parts = line.split()
            d = t["draftlog"]
            d["lines"] += 1
            if len(parts) >= 6 and parts[4] == "0":
                d["missed"] += 1
                rank = int(parts[5])
                d["rank1"] += rank == 1
                d["rank2"] += rank == 2
                d["absent"] += rank == -1
        elif line.startswith("widetwin "):
            parts = line.split()
            if len(parts) >= 9:
                w = t["widetwin"]
                w["rows"] += 1
                w["same"] += parts[3] == "1"
                kl = float(parts[5])
                w["kl_sum"] += kl
                w["kl_max"] = max(w["kl_max"], kl)
    return t


def merge_logs(totals):
    out = parse_log("")
    for t in totals:
        out["prompt_tokens"] += t["prompt_tokens"]
        out["phase"] = [a + b for a, b in zip(out["phase"], t["phase"])]
        for key in ("draftlog", "stalls", "barriers", "widetwin"):
            for k, v in t[key].items():
                out[key][k] = max(out[key][k], v) if k in ("max_ms", "kl_max") else out[key][k] + v
    return out


# ---- the table ----


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    return f"{statistics.median(values):.1f}[{min(values):.0f}-{max(values):.0f}]"


def share(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "none"


def report(plan, stems, write):
    """The table of every configuration's launches; the summary as a dict."""
    summary = {}
    workloads = []
    for config in plan["configs"]:
        results = [json.loads(pathlib.Path(f"{s}.json").read_text()) for s in stems[config["name"]]]
        logs = [parse_log(pathlib.Path(f"{s}.log").read_text(errors="replace")) for s in stems[config["name"]]]
        rates = {}
        for r in results:
            for w, v in r["workloads"].items():
                if w not in workloads:
                    workloads.append(w)
                runs = v["runs"]
                rates.setdefault(w, {"client": [], "server": []})
                rates[w]["client"] += [x.get("generate_tok_s") for x in runs]
                rates[w]["server"] += [x.get("server_generate_tok_s") for x in runs]
        summary[config["name"]] = {"rates": rates, "log": merge_logs(logs), "launches": len(results)}

    write("generation tok/s, median[min-max] over all runs of all launches; client / server clock")
    write("config".ljust(10) + "".join(w.ljust(28) for w in workloads))
    for name, s in summary.items():
        cells = []
        for w in workloads:
            r = s["rates"].get(w)
            cells.append((f"{spread(r['client'])} / {spread(r['server'])}" if r else "-").ljust(28))
        write(name.ljust(10) + "".join(cells))
    write("")
    for name, s in summary.items():
        g = s["log"]
        p = g["phase"]
        parts = [f"{name}: {s['launches']} launches"]
        if g["prompt_tokens"]:
            pt = g["prompt_tokens"]
            parts.append(f"prompt tokens {min(pt)}-{max(pt)} (median {statistics.median(pt):.0f}, {len(pt)} requests)")
        if any(p):
            parts.append(f"drafts came: thought {share(p[0], p[1])}, text {share(p[2], p[3])}, tool call {share(p[4], p[5])}")
        d = g["draftlog"]
        if d["lines"]:
            parts.append(
                f"draftlog {d['lines']} lines, {d['missed']} missed: rank 1 {share(d['rank1'], d['missed'])}, "
                f"rank 2 {share(d['rank2'], d['missed'])}, not a candidate {share(d['absent'], d['missed'])}"
            )
        st = g["stalls"]
        parts.append(
            f"stalls {st['count']}"
            + (
                f" (longest {st['max_ms']:.0f} ms; page-ins {st['pageins']}, swap-ins {st['swapins']}, major faults {st['majflt']})"
                if st["count"]
                else ""
            )
        )
        b = g["barriers"]
        if b["forwards"]:
            parts.append(f"barriers {b['sum'] / b['forwards']:.0f} per decode forward")
        wt = g["widetwin"]
        if wt["rows"]:
            parts.append(
                f"widetwin {wt['rows']} rows, top-1 same {wt['same'] / wt['rows']:.4f}, mean KL {wt['kl_sum'] / wt['rows']:.3e}, max KL {wt['kl_max']:.3e}"
            )
        write("; ".join(parts))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("plan", help="the plan, a JSON file (see the top of this file)")
    p.add_argument("--out-dir", required=True, help="folder for the server logs, the bench results and sweep.json")
    p.add_argument("--dry-run", action="store_true", help="check the plan and print the launches without running them")
    args = p.parse_args(argv)

    def log(text):
        print(text, file=sys.stderr, flush=True)

    try:
        plan = load_plan(args.plan)
    except (OSError, ValueError) as e:
        return fail(f"cannot read the plan: {e}")
    try:
        gone = missing_settings(plan["binary"], plan["configs"])
    except OSError as e:
        return fail(f"cannot read the binary: {e}")
    if gone:
        for name, keys in gone.items():
            log(f"error: {name}: {plan['binary']} does not contain {', '.join(keys)}; it would ignore them")
        return 2
    f = fields(plan)
    order = [(i, c) for i in range(int(plan.get("launches", 2))) for c in plan["configs"]]
    if args.dry_run:
        for i, c in order:
            env = " ".join(f"{k}={v}" for k, v in c.get("env", {}).items())
            print(f"{c['name']} launch {i + 1}: {env} {' '.join(server_command(plan, c, int(plan.get('port', 8091)), f))}")
        return 0
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stems = {c["name"]: [] for c in plan["configs"]}
    try:
        for i, c in order:
            stems[c["name"]].append(launch(plan, c, i, out_dir, f, log))
    except (OSError, RuntimeError) as e:
        return fail(str(e))
    summary = report(plan, stems, print)
    (out_dir / "sweep.json").write_text(json.dumps({"plan": plan, "summary": summary}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
