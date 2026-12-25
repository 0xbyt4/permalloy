"""Tests of sweep.py: launches of bench/fake_server.py in place of the engine. No model and no network beyond 127.0.0.1.

python3 -I bench/test_sweep.py
"""

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import socket
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("sweep", HERE / "sweep.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)

# A stand-in for the engine: prints the evidence lines an engine run would, with the settings it was given, then
# serves the fake chat API until it is stopped.
SERVER = r"""
import importlib.util, os, sys, threading
spec = importlib.util.spec_from_file_location("fake_server", sys.argv[1])
fake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fake)
port = int(sys.argv[2])
print("profile " + sys.argv[3])
print("settings " + " ".join(sorted(k for k in os.environ if k.startswith("PERMALLOY_"))))
print("request 3: 110 prompt tokens (0 cached) at 949 tok/s, 512 generated at 102.7 tok/s, 271 of 422 drafts came")
print("request 5: 139 prompt tokens (12 cached) at 949 tok/s, 512 generated at 102.7 tok/s, 271 of 422 drafts came")
print("timing drafts by phase: thought 30 of 40, text 5 of 10, tool call 9 of 10")
print("timing decode: 100 forwards, 3.00 rows each, ms each: gpu 18.0; 2.0 command buffers, 765 dispatches each, 600 of them behind a barrier")
print("timing decode: 300 forwards, 2.00 rows each, ms each: gpu 14.0; 2.0 command buffers, 760 dispatches each, 400 of them behind a barrier")
print("stall decode: 3 rows, waited 270.5 ms past its 18.000 ms of GPU (sched 270.0, driver 269.9); while waiting: system page-ins 1200, swap-ins 0, decompressions 5; this process's major faults 3")
for line in ["draftlog 1 0.9000 0.9000 1 0 0.9000", "draftlog 2 0.5000 0.6000 0 1 0.3000",
             "draftlog 1 0.4000 0.4000 0 2 0.1000", "draftlog 3 0.2000 0.5000 0 -1 0.0000",
             "widetwin 120 0 1 1.0e-02 2.0e-04 11 11 0.50000", "widetwin 121 1 0 3.0e-02 6.0e-04 12 13 0.00100"]:
    print(line)
sys.stdout.flush()
s = fake.serve(port, 4000.0, 400.0, 40)
threading.Event().wait()
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SweepTest(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        (self.dir / "server.py").write_text(SERVER)
        # The "binary": the settings it knows are the strings in it.
        self.binary = self.dir / "engine"
        self.binary.write_bytes(b"\x00PERMALLOY_TIMING\x00PERMALLOY_ROWS_ADAPT\x00")
        self.port = free_port()

    def plan(self, configs, **extra):
        plan = {
            "binary": str(self.binary),
            "port": self.port,
            "launches": 2,
            "settle_s": 0,
            "load_timeout_s": 30,
            "bench_args": ["--runs", "2", "--workloads", "prose,copy", "--warmup", "0", "--tag", "t"],
            "command": [sys.executable, "-I", str(self.dir / "server.py"), str(HERE / "fake_server.py"), "{port}", "{profile}"],
            "configs": configs,
            **extra,
        }
        path = self.dir / "plan.json"
        path.write_text(json.dumps(plan))
        return path

    def run_sweep(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = sweep.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_runs_every_launch_in_turn_and_prints_one_table(self):
        configs = [
            {"name": "A", "profile": "fast", "env": {"PERMALLOY_TIMING": "1"}},
            {"name": "B", "profile": "exact", "env": {"PERMALLOY_TIMING": "1", "PERMALLOY_ROWS_ADAPT": "1"}},
        ]
        out_dir = self.dir / "out"
        # A setting in the runner's own environment does not reach the server.
        os.environ["PERMALLOY_SPIN"] = "1"
        try:
            code, out, err = self.run_sweep([str(self.plan(configs)), "--out-dir", str(out_dir)])
        finally:
            del os.environ["PERMALLOY_SPIN"]
        self.assertEqual(code, 0, err)
        # Interleaved: A B A B.
        launches = [line.split(":")[0] for line in err.splitlines() if "bench running" in line]
        self.assertEqual(launches, ["A launch 1", "B launch 1", "A launch 2", "B launch 2"])
        for name, profile, settings in (("A", "fast", "PERMALLOY_TIMING"), ("B", "exact", "PERMALLOY_ROWS_ADAPT PERMALLOY_TIMING")):
            for i in (1, 2):
                text = (out_dir / f"{name}_{i}.log").read_text()
                self.assertIn(f"profile {profile}\n", text)
                self.assertIn(f"settings {settings}\n", text)
                runs = json.loads((out_dir / f"{name}_{i}.json").read_text())["workloads"]["prose"]["runs"]
                self.assertEqual(len(runs), 2)
        lines = out.splitlines()
        self.assertIn("prose", lines[1])
        self.assertIn("copy", lines[1])
        row = next(line for line in lines if line.startswith("A "))
        # Four runs a workload (2 launches x 2 runs), median[min-max]; the fake server makes 400 tok/s.
        self.assertRegex(row, r"\d+\.\d\[\d+-\d+\] / n/a")
        a = next(line for line in lines if line.startswith("A: "))
        self.assertIn("2 launches", a)
        self.assertIn("prompt tokens 110-139 (median 124, 4 requests)", a)
        self.assertIn("thought 60/80 (75%), text 10/20 (50%), tool call 18/20 (90%)", a)
        self.assertIn("draftlog 8 lines, 6 missed: rank 1 2/6 (33%), rank 2 2/6 (33%), not a candidate 2/6 (33%)", a)
        self.assertIn("stalls 2 (longest 270 ms; page-ins 2400, swap-ins 0, major faults 6)", a)
        # Forward-weighted: (100 x 600 + 300 x 400) / 400 = 450.
        self.assertIn("barriers 450 per decode forward", a)
        self.assertIn("widetwin 4 rows, top-1 same 0.5000, mean KL 4.000e-04, max KL 6.000e-04", a)
        summary = json.loads((out_dir / "sweep.json").read_text())["summary"]
        self.assertEqual(len(summary["B"]["rates"]["copy"]["client"]), 4)
        self.assertFalse(sweep.port_in_use(self.port), "a server was left running")

    def test_reads_the_engine_lines_in_their_full_form(self):
        # The lines as src/api.zig, src/model.zig and src/state.zig print them.
        text = "\n".join([
            "request 3: 110 prompt tokens (0 cached) at 949 tok/s, 512 generated at 102.7 tok/s, 271 of 422 drafts came (19 of 22 that repeat the text)",
            "timing decode: 241 forwards, 3.00 rows each, ms each: prep 0.003 ngrams 0.533 embd 0.002 encode 0.381 wait 17.873 run 18.254 gpu 18.024; 2.0 command buffers, 765 dispatches each, 612 of them behind a barrier",
            "timing decode gaps: ms each: sched 0.114 (driver 0.099) between 0.001 wake 0.079; 0 forwards waited over 1 ms past their GPU time, the most 0.279 ms",
            "timing decode rows 2: 102 forwards, ms each: gpu 14.249 wait 14.117",
            "timing drafts by phase: thought 1 of 2, text 3 of 4, tool call 5 of 6",
            "stall mtp-head: 1 rows, waited 5193.6 ms past its 0.485 ms of GPU (sched 5193.0, driver 5192.9); while waiting: system page-ins 0, swap-ins 0, decompressions 0; this process's major faults 0",
            "draftlog 2 0.4100 0.5200 0 1 0.2300",
            "widetwin 4100 3 1 2.5e-03 1.2e-05 220 220 0.81250",
        ])
        t = sweep.parse_log(text)
        self.assertEqual(t["prompt_tokens"], [110])
        self.assertEqual(t["barriers"], {"forwards": 241, "sum": 241 * 612.0})
        self.assertEqual(t["phase"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(t["stalls"]["count"], 1)
        self.assertEqual(t["stalls"]["max_ms"], 5193.6)
        self.assertEqual((t["draftlog"]["missed"], t["draftlog"]["rank1"]), (1, 1))
        self.assertEqual((t["widetwin"]["rows"], t["widetwin"]["same"]), (1, 1))

    def test_refuses_a_setting_the_binary_does_not_have(self):
        configs = [{"name": "A", "env": {"PERMALLOY_TIMING": "1"}}, {"name": "C", "env": {"PERMALLOY_COPY_MAX": "6"}}]
        code, out, err = self.run_sweep([str(self.plan(configs)), "--out-dir", str(self.dir / "out")])
        self.assertEqual(code, 2)
        self.assertIn("C: ", err)
        self.assertIn("does not contain PERMALLOY_COPY_MAX", err)
        self.assertFalse((self.dir / "out").exists(), "nothing may start")

    def test_refuses_when_the_port_is_taken(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", self.port))
            s.listen()
            code, out, err = self.run_sweep([str(self.plan([{"name": "A", "env": {}}])), "--out-dir", str(self.dir / "out")])
        self.assertEqual(code, 2)
        self.assertIn(f"port {self.port} is in use", err)

    def test_refuses_a_plan_without_names_or_with_other_variables(self):
        for configs in ([{"env": {}}], [{"name": "A"}, {"name": "A"}], [{"name": "A", "env": {"PATH": "/"}}], [{"name": "A", "env": {"ENGINE_SPIN": "1"}}]):
            code, out, err = self.run_sweep([str(self.plan(configs)), "--out-dir", str(self.dir / "out")])
            self.assertEqual(code, 2, configs)
            self.assertIn("cannot read the plan", err)

    def test_dry_run_shows_the_engine_command_under_the_sandbox(self):
        path = self.dir / "plan.json"
        plan = {
            "binary": str(self.binary),
            "model": str(self.dir / "m.gguf"),
            "launches": 1,
            "configs": [{"name": "A", "profile": "fast", "env": {"PERMALLOY_TIMING": "1"}}],
        }
        path.write_text(json.dumps(plan))
        code, out, err = self.run_sweep([str(path), "--out-dir", str(self.dir / "out"), "--dry-run"])
        self.assertEqual(code, 0, err)
        self.assertIn("A launch 1: PERMALLOY_TIMING=1 sandbox-exec -f ", out)
        for part in (
            "server.sb",
            f"BINARY={self.binary.resolve()}",
            f"MODEL_DIR={self.dir.resolve()}",
            "--profile fast",
            "--no-warm",
            "--slots 1",
        ):
            self.assertIn(part, out)


if __name__ == "__main__":
    unittest.main()
