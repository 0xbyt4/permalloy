"""Tests of bench.py against fake_server.py. No model and no network beyond 127.0.0.1.

python3 -I bench/test_bench.py
"""

import contextlib
import http.client
import importlib.util
import io
import json
import os
import pathlib
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load("bench")
fake = load("fake_server")


class Clock:
    """The time module for bench.py and the fake server, with a time that only the server's sleeps move: the rates
    measured do not depend on how busy the machine is, and no test waits.

    A thread of the server has its own time, from the client's at the request. The server sends it ahead of each event,
    and the client's time becomes an event's when it reads the event (`Response`)."""

    def __init__(self):
        self.now = 0.0
        self.server = threading.local()

    def perf_counter(self):
        return getattr(self.server, "now", self.now)

    def sleep(self, seconds):
        self.server.now = self.perf_counter() + seconds

    def __getattr__(self, name):
        return getattr(time, name)


CLOCK = Clock()


class Response(http.client.HTTPResponse):
    def readline(self, limit=-1):
        line = super().readline(limit)
        if line.startswith(b": at "):
            CLOCK.now = float(line[5:])
        return line


def serve(**options):
    return fake.serve(clock=CLOCK, **options)


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    clock = mock.patch.object(bench, "time", CLOCK)
    reads = mock.patch.object(http.client.HTTPConnection, "response_class", Response)
    with clock, reads, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = bench.main(argv)
    return code, out.getvalue(), err.getvalue()


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.server = serve(prompt_tok_s=4000.0, generate_tok_s=200.0, reply_tokens=40)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_rates_match_the_server(self):
        code, out, err = run(["--url", self.url, "--runs", "2", "--long-records", "300", "--tag", "t"])
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual(result["model"], "fake-model")
        self.assertEqual(set(result["workloads"]), {"prose", "code", "copy", "long", "mixed", "agent"})
        code, out, err = run(["--url", self.url, "--runs", "2", "--workloads", "turns", "--tag", "t"])
        self.assertEqual(code, 0, err)
        # The fake server sends the reply back word for word, so turn 2 reads all of turn 1 from its cache.
        for r in json.loads(out)["workloads"]["turns"]["runs"]:
            self.assertEqual(r["reuse_share"], 1.0)
            self.assertEqual(r["turn2_reread_tokens"], 0)
            self.assertEqual(r["turn1_tool_calls"], 1)
        for name, w in result["workloads"].items():
            if name == "agent":
                continue
            for r in w["runs"]:
                self.assertLessEqual(r["cached_tokens"], 2, name)  # the role and "Request" before the tag
                self.assertEqual(r["completion_tokens"], 40, name)
                if name == "long":
                    continue
                # The server's own rate: only its sleeps, one a token, move the clock.
                self.assertAlmostEqual(r["generate_tok_s"], 200, delta=0.1, msg=name)
                self.assertIsNone(r["generate_note"], name)
        # The long prompt takes longer to read (over 1.2 s) than its 40-token reply takes to make (0.2 s): the
        # generation rate is not reported, and the summary has none.
        for r in result["workloads"]["long"]["runs"]:
            self.assertIsNone(r["generate_tok_s"])
            self.assertGreater(r["generate_s"], 0)
            self.assertIn("short reply", r["generate_note"])
        self.assertIsNone(result["workloads"]["long"]["summary"]["generate_tok_s"]["median"])
        long_run = result["workloads"]["long"]["runs"][0]
        self.assertGreater(long_run["prompt_tokens"], 5000)
        self.assertLess(long_run["prompt_tok_s"], 4000 * 1.05)
        self.assertGreater(long_run["prompt_tok_s"], 4000 * 0.6)
        copy_run = result["workloads"]["copy"]["runs"][0]
        self.assertEqual(copy_run["tool_calls"], 1)
        self.assertEqual(copy_run["finish_reason"], "tool_calls")
        mixed_run = result["workloads"]["mixed"]["runs"][0]
        self.assertEqual(mixed_run["tool_calls"], 1)
        # The fake server reports no draft counters, so the result has none.
        self.assertNotIn("drafts", mixed_run)
        self.assertNotIn("draft_accept_rate", result["workloads"]["mixed"]["summary"])

    def test_requests_are_fixed_and_uncached(self):
        code, _, err = run(["--url", self.url, "--runs", "2", "--workloads", "prose", "--warmup", "0", "--tag", "x"])
        self.assertEqual(code, 0, err)
        bodies = self.server.requests
        self.assertEqual(len(bodies), 4)
        self.assertTrue(all(b["seed"] == 1 and b["stream"] and b["temperature"] == 0.0 for b in bodies))
        self.assertEqual([b["max_tokens"] for b in bodies], [1, 512, 1, 512])
        systems = [b["messages"][0]["content"] for b in bodies]
        self.assertEqual(len(set(systems)), 4)
        self.assertEqual([b["messages"][1:] for b in bodies[1:]], [bodies[0]["messages"][1:]] * 3)
        self.assertNotIn("chat_template_kwargs", bodies[0])

    def test_same_tag_same_requests(self):
        run(["--url", self.url, "--runs", "1", "--workloads", "long", "--warmup", "0", "--tag", "same"])
        first = list(self.server.requests)
        self.server.requests.clear()
        self.server.kept.clear()
        run(["--url", self.url, "--runs", "1", "--workloads", "long", "--warmup", "0", "--tag", "same"])
        self.assertEqual(first, self.server.requests)

    def test_context_records_go_before_the_task(self):
        code, _, err = run(["--url", self.url, "--runs", "1", "--workloads", "prose,long", "--warmup", "0"])
        self.assertEqual(code, 0, err)
        plain = [b["messages"][1]["content"] for b in self.server.requests]
        self.server.requests.clear()
        code, _, err = run(
            ["--url", self.url, "--runs", "1", "--workloads", "prose,long", "--warmup", "0", "--context-records", "50"]
        )
        self.assertEqual(code, 0, err)
        padded = [b["messages"][1]["content"] for b in self.server.requests]
        self.assertTrue(padded[0].endswith(plain[0]))
        self.assertIn("Entry 50:", padded[0])
        self.assertNotIn("Entry 51:", padded[0])
        self.assertEqual(padded[1], padded[0])
        self.assertEqual(padded[2:], plain[2:])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.parse_args(["--context-records", "-1"])

    def test_thinking_switch(self):
        code, _, err = run(["--url", self.url, "--runs", "1", "--workloads", "prose", "--thinking", "off"])
        self.assertEqual(code, 0, err)
        self.assertTrue(all(b["chat_template_kwargs"] == {"enable_thinking": False} for b in self.server.requests))

    def test_out_file_and_v1_url(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.json")
            code, out, err = run(["--url", self.url + "/v1", "--runs", "1", "--workloads", "code", "--out", path])
            self.assertEqual(code, 0, err)
            self.assertEqual(out, "")
            with open(path) as f:
                self.assertEqual(json.load(f)["workloads"]["code"]["summary"]["completion_tokens"]["median"], 40)

    def test_mixed_thinks_unless_told_otherwise(self):
        run(["--url", self.url, "--runs", "1", "--workloads", "mixed,prose", "--warmup", "0"])
        mixed, prose = self.server.requests[0], self.server.requests[2]
        self.assertEqual(mixed["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(mixed["tools"][0]["function"]["name"], "write_file")
        self.assertNotIn("chat_template_kwargs", prose)
        self.server.requests.clear()
        run(["--url", self.url, "--runs", "1", "--workloads", "mixed", "--warmup", "0", "--thinking", "off"])
        self.assertEqual(self.server.requests[0]["chat_template_kwargs"], {"enable_thinking": False})

    def test_compare(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.json"), os.path.join(d, "b.json")
            code, _, err = run(["--url", self.url, "--runs", "2", "--workloads", "prose,code", "--out", a])
            self.assertEqual(code, 0, err)
            sent = len(self.server.requests)
            # B is A with prose generating three times as fast and no code workload.
            with open(a) as f:
                result = json.load(f)
            del result["workloads"]["code"]
            for r in result["workloads"]["prose"]["runs"]:
                r["generate_tok_s"] *= 3
            result["workloads"]["prose"]["summary"] = bench.summary(result["workloads"]["prose"]["runs"])
            with open(b, "w") as f:
                json.dump(result, f)
            code, out, err = run(["--compare", a, b])
            self.assertEqual(code, 0, err)
            rows = {tuple(line.split()[:2]): line for line in out.splitlines() if line.startswith("prose")}
            self.assertIn(" 3.00  apart", rows[("prose", "generate_tok_s")])
            self.assertIn(" 1.00  overlap", rows[("prose", "prompt_tok_s")])
            self.assertIn("in one result only: code", out)
            self.assertNotIn("note:", out)
            result["top_k"] = 20
            with open(b, "w") as f:
                json.dump(result, f)
            code, out, err = run(["--compare", a, b])
            self.assertIn("note:", out)
            with open(b, "w") as f:
                del result["top_k"]
                result["top_p"] = 0.8
                json.dump(result, f)
            code, out, err = run(["--compare", a, b])
            self.assertIn("note:", out)
            self.assertNotIn("warning:", out)
            # A longer context makes the rates themselves different: a warning, naming both values.
            del result["top_p"]
            result["context_records"] = 1500
            with open(b, "w") as f:
                json.dump(result, f)
            code, out, err = run(["--compare", a, b])
            self.assertIn("warning: the two results were made at different context lengths (--context-records 0 vs 1500)", out)
            # A result from before --context-records (no such field) counts as 0.
            del result["context_records"]
            result["long_records"] = 300
            with open(b, "w") as f:
                json.dump(result, f)
            with open(a) as f:
                older = json.load(f)
            del older["context_records"]
            with open(a, "w") as f:
                json.dump(older, f)
            code, out, err = run(["--compare", a, b])
            self.assertIn("(--long-records 400 vs 300)", out)
            self.assertNotIn("--context-records", out)
            self.assertEqual(len(self.server.requests), sent)  # --compare sends no request
            code, _, err = run(["--compare", a, os.path.join(d, "missing.json")])
            self.assertEqual(code, 2)
            self.assertIn("cannot compare", err)

    def test_server_temperature_sends_none(self):
        code, out, err = run(["--url", self.url, "--runs", "1", "--workloads", "prose", "--temperature", "server"])
        self.assertEqual(code, 0, err)
        self.assertIsNone(json.loads(out)["temperature"])
        self.assertTrue(all("temperature" not in b for b in self.server.requests))
        self.server.requests.clear()
        run(["--url", self.url, "--runs", "1", "--workloads", "prose", "--warmup", "0", "--temperature", "0.6"])
        self.assertTrue(all(b["temperature"] == 0.6 for b in self.server.requests))
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                bench.parse_args(["--temperature", "warm"])

    def test_top_p_and_top_k(self):
        code, out, err = run(["--url", self.url, "--runs", "1", "--workloads", "prose", "--top-p", "0.95", "--top-k", "20"])
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual((result["top_p"], result["top_k"]), (0.95, 20))
        self.assertTrue(all(b["top_p"] == 0.95 and b["top_k"] == 20 for b in self.server.requests))
        self.server.requests.clear()
        code, out, err = run(["--url", self.url, "--runs", "1", "--workloads", "prose"])
        self.assertEqual(code, 0, err)
        self.assertEqual((json.loads(out)["top_p"], json.loads(out)["top_k"]), (None, None))
        self.assertTrue(all("top_p" not in b and "top_k" not in b for b in self.server.requests))
        for bad in (["--top-p", "0"], ["--top-p", "1.5"], ["--top-k", "-1"], ["--top-k", "2.5"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    bench.parse_args(bad)

    def test_unknown_workload(self):
        code, _, err = run(["--url", self.url, "--workloads", "prose,poetry"])
        self.assertEqual(code, 2)
        self.assertIn("poetry", err)


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.server = serve(prompt_tok_s=20000.0, generate_tok_s=200.0, reply_tokens=20, reasoning_tokens=30, timings=True)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_three_turns_with_the_tools_answers(self):
        code, out, err = run(["--url", self.url, "--runs", "2", "--workloads", "agent", "--warmup", "0", "--tag", "a"])
        self.assertEqual(code, 0, err)
        chats = [b for b in self.server.requests if "messages" in b]
        self.assertEqual(len(chats), 6)
        first, second, third = chats[:3]
        self.assertEqual(first["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual([t["function"]["name"] for t in first["tools"]], ["list_dir", "read_file", "search", "edit_file", "run_command"])
        task = first["messages"][1]["content"]
        self.assertIn(f"Entry {bench.AGENT_RECORDS}:", task)
        self.assertNotIn(f"Entry {bench.AGENT_RECORDS + 1}:", task)
        self.assertTrue(task.endswith(bench.AGENT_TASK))
        # Each turn sends the last one's messages, its reply with the thought, and the tool's answer to the call.
        self.assertEqual(second["messages"][:-2], first["messages"])
        self.assertEqual(third["messages"][:-2], second["messages"])
        sent, answer = third["messages"][-2:]
        self.assertEqual(sent["reasoning_content"].split(), [f"r{i}" for i in range(30)])
        self.assertEqual(sent["tool_calls"][0]["function"]["name"], "list_dir")
        self.assertEqual(answer, {"role": "tool", "tool_call_id": "call_0", "content": "README.md\ndata/\ndata/ledger.txt\ntools/\ntools/report.py"})
        # Every turn is generated in full, under one tag: the later turns' prompts come from the cache.
        self.assertTrue(all(b["max_tokens"] == 3072 for b in chats))
        self.assertEqual(len({b["messages"][0]["content"] for b in chats}), 2)
        result = json.loads(out)["workloads"]["agent"]
        r = result["runs"][0]
        turns = r["turns"]
        self.assertEqual([t["turn"] for t in turns], [1, 2, 3])
        for t in turns:
            self.assertEqual((t["completion_tokens"], t["thought_tokens"], t["text_tokens"]), (50, 30, 20))
            self.assertEqual(t["tools"], ["list_dir"])
            self.assertEqual(t["finish_reason"], "tool_calls")
            for key in ("thinking_tok_s", "text_tok_s", "generate_tok_s", "server_generate_tok_s"):
                self.assertLess(t[key], 200 * 1.05, key)
                self.assertGreater(t[key], 200 * 0.6, key)
        self.assertLessEqual(turns[0]["cached_tokens"], 2)
        # A later turn reads only the tool's answer and the template's tokens around it, never the reply again.
        for t in turns[1:]:
            self.assertGreater(t["cached_tokens"], turns[0]["prompt_tokens"])
            self.assertLess(t["reread_tokens"], 20)
        self.assertEqual(r["reread_tokens_per_turn"], (turns[1]["reread_tokens"] + turns[2]["reread_tokens"]) / 2)
        self.assertEqual((r["thought_tokens"], r["text_tokens"]), (90, 60))
        self.assertGreater(r["first_prompt_tok_s"], 20000 * 0.5)
        for key in ("thinking_tok_s", "text_tok_s", "generate_tok_s", "server_generate_tok_s", "reread_tokens_per_turn"):
            self.assertIsNotNone(result["summary"][key]["median"], key)
        self.assertIn("agent  run 1 turn 3:", err)

    def test_three_turns_through_completion_as_the_app_sends_them(self):
        code, out, err = run(["--url", self.url, "--runs", "1", "--workloads", "agent", "--warmup", "0", "--tag", "a", "--endpoint", "completion"])
        self.assertEqual(code, 0, err)
        sent = [b for b in self.server.requests if "prompt" in b]
        self.assertEqual(len(sent), 3)
        self.assertEqual(len(sent), len(self.server.requests))
        kept, v = self.server.ids_kept, self.server.vocab
        # Each turn sends the last turn's ids as they came, then the tool's answer and the generation prompt.
        for turn in (1, 2):
            self.assertEqual(sent[turn]["prompt"][: len(kept[turn - 1])], kept[turn - 1])
            tail = sent[turn]["prompt"][len(kept[turn - 1]) :]
            self.assertEqual(tail[:2], [v["<|im_start|>"], v["tool"]])
            self.assertIn(v["tools/report.py"], tail)  # the list_dir answer
            self.assertEqual(tail[-3:], [v["<|im_start|>"], v["assistant"], v["<think>"]])
        r = json.loads(out)["workloads"]["agent"]["runs"][0]
        for t in r["turns"]:
            # 30 thought words, then </think>, the call's 6 tags and 20 words, and the stop token, not counted.
            self.assertEqual((t["completion_tokens"], t["thought_tokens"], t["text_tokens"]), (57, 30, 27))
            self.assertEqual(t["tools"], ["list_dir"])
            self.assertEqual(t["finish_reason"], "tool_calls")
            for key in ("thinking_tok_s", "text_tok_s", "generate_tok_s", "server_generate_tok_s"):
                self.assertLess(t[key], 200 * 1.05, key)
                self.assertGreater(t[key], 200 * 0.5, key)
        for t in r["turns"][1:]:
            self.assertLess(t["reread_tokens"], 20)

    def test_a_reply_text_reads_back_as_a_message(self):
        text = "Look at the folder.\n</think>\n\nFirst the files.\n<tool_call>\n<function=edit_file>\n<parameter=path>\ntools/report.py\n</parameter>\n<parameter=old_text>\n    a = 1\n</parameter>\n</function>\n</tool_call>"
        m = bench.reply_message(text, True)
        self.assertEqual(m["reasoning_content"], "Look at the folder.")
        self.assertEqual(m["content"], "First the files.")
        self.assertEqual(m["tool_calls"][0]["function"]["name"], "edit_file")
        self.assertEqual(json.loads(m["tool_calls"][0]["function"]["arguments"]), {"path": "tools/report.py", "old_text": "    a = 1"})
        # Thinking off: no thought; a reply cut inside a call still names the call.
        m = bench.reply_message("Done.<tool_call>\n<function=list_dir>\n<parameter=path>\n.", False)
        self.assertIsNone(m["reasoning_content"])
        self.assertEqual((m["content"], m["tool_calls"][0]["function"]["name"]), ("Done.", "list_dir"))

    def test_context_records_set_the_ledger(self):
        code, _, err = run(["--url", self.url, "--runs", "1", "--workloads", "agent", "--warmup", "0", "--context-records", "40"])
        self.assertEqual(code, 0, err)
        task = self.server.requests[0]["messages"][1]["content"]
        self.assertIn("Entry 40:", task)
        self.assertNotIn("Entry 41:", task)

    def test_no_tokenize_gives_null_split_rates(self):
        server = serve(generate_tok_s=200.0, reply_tokens=10, reasoning_tokens=10, no_tokenize=True)
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            code, out, err = run(["--url", url, "--runs", "1", "--workloads", "agent", "--warmup", "0", "--context-records", "20"])
            self.assertEqual(code, 0, err)
            r = json.loads(out)["workloads"]["agent"]["runs"][0]
            self.assertIsNone(r["thinking_tok_s"])
            self.assertIsNone(r["text_tok_s"])
            self.assertIsNotNone(r["generate_tok_s"])
            self.assertIn("cannot tokenize", err)
        finally:
            server.shutdown()
            server.server_close()

    def test_a_reply_without_a_call_gets_the_follow_up(self):
        reply = {"role": "assistant", "content": "The cause is the origin column.", "reasoning_content": "think", "tool_calls": None}
        out = bench.agent_next([{"role": "user", "content": "task"}], reply, None, True)
        self.assertEqual(out[1], {"role": "assistant", "content": "The cause is the origin column.", "reasoning_content": "think"})
        self.assertEqual(out[2], {"role": "user", "content": bench.AGENT_FOLLOW_UP})
        self.assertNotIn("reasoning_content", bench.agent_next([], reply, None, False)[0])


class AgentProjectTest(unittest.TestCase):
    """The tools' answers are what the project would give: the script really has the bug, and the fix fixes it."""

    def setUp(self):
        import random

        self.text = bench.ledger(60, random.Random(3))
        self.project = bench.AgentProject(self.text)

    def call(self, name, **args):
        return self.project.answer({"function": {"name": name, "arguments": json.dumps(args)}})

    def script_output(self):
        scope = {"__name__": "report"}
        exec(self.project.script, scope)
        return "\n".join(f"{city:14} {crates:6}" for city, crates in scope["arrivals"](self.text.splitlines()))

    def test_run_edit_and_run_again(self):
        before = self.call("run_command", command="python3 tools/report.py data/ledger.txt")
        self.assertEqual(before, self.script_output())
        self.assertEqual(self.call("read_file", path="tools/report.py"), bench.REPORT)
        self.assertEqual(self.call("edit_file", path="tools/report.py", old_text="totals[origin]", new_text="totals[destination]"), "Edited tools/report.py.")
        after = self.call("run_command", command="python3 tools/report.py data/ledger.txt")
        self.assertEqual(after, self.script_output())
        self.assertNotEqual(after, before)
        # The fixed totals are the crates each city received.
        received = {}
        for line in self.text.splitlines()[1:]:
            crates, rest = line.split(": ", 1)[1].split(" crates of ", 1)
            city = rest.split(" for ", 1)[1].split(" on day ", 1)[0]
            received[city] = received.get(city, 0) + int(crates)
        self.assertEqual({row[:14].strip(): int(row[14:]) for row in after.splitlines()}, received)

    def test_other_tools_and_errors(self):
        self.assertIn("tools/report.py", self.call("list_dir", path="."))
        self.assertTrue(self.call("read_file", path="data/ledger.txt").endswith("(61 lines in all; the rest is in the first message)"))
        self.assertEqual(self.call("read_file", path="nope.py"), "error: no such file: nope.py")
        self.assertEqual(self.call("search", pattern="totals[origin]", path="tools/report.py"), "18:         totals[origin] += int(crates)")
        self.assertEqual(self.call("search", pattern="zzz", path="tools/report.py"), "no matches")
        self.assertIn("exactly once", self.call("edit_file", path="tools/report.py", old_text="totals", new_text="x"))
        self.assertIn("may not be edited", self.call("edit_file", path="data/ledger.txt", old_text="a", new_text="b"))
        self.assertIn("only `python3", self.call("run_command", command="ls"))
        self.assertEqual(self.call("delete", path="x"), "error: unknown tool: delete")
        self.assertIn("not valid JSON", self.project.answer({"function": {"name": "list_dir", "arguments": "{"}}))


class EdgeTest(unittest.TestCase):
    def test_server_rates_and_samplers(self):
        server = serve(prompt_tok_s=2000, generate_tok_s=100, timings=True)
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            argv = ["--url", url, "--runs", "1", "--workloads", "prose", "--model", "m", "--warmup", "0"]
            code, out, err = run(argv + ["--samplers", "top_p,top_k,temperature"])
            self.assertEqual(code, 0, err)
            result = json.loads(out)
            self.assertEqual(result["samplers"], ["top_p", "top_k", "temperature"])
            self.assertTrue(all(b["samplers"] == ["top_p", "top_k", "temperature"] for b in server.requests))
            r = result["workloads"]["prose"]["runs"][0]
            self.assertIn(f"tok/s (server {r['server_generate_tok_s']})", err)
            # A reply shorter than its prompt's read: no client rate, and the progress line and the note point to
            # the server's clock.
            code, out, err = run(["--url", url, "--runs", "1", "--workloads", "long", "--model", "m", "--warmup", "0"])
            self.assertEqual(code, 0, err)
            lr = json.loads(out)["workloads"]["long"]["runs"][0]
            self.assertIsNone(lr["generate_tok_s"])
            self.assertTrue(lr["generate_note"].endswith("; use server_generate_tok_s"))
            self.assertIn(f"at {lr['server_generate_tok_s']} tok/s by the server's clock (client rate not reported: short reply)", err)
            self.assertAlmostEqual(r["server_generate_tok_s"], 100, delta=0.1)
            self.assertAlmostEqual(r["server_prompt_tok_s"], 2000, delta=2)
            self.assertIn("server_generate_tok_s", result["workloads"]["prose"]["summary"])
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    bench.parse_args(["--samplers", "top_p,,temperature"])
        finally:
            server.shutdown()
            server.server_close()
        # Without timings the server rates are null.
        server = serve()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            out = run(["--url", url, "--runs", "1", "--workloads", "prose", "--model", "m", "--warmup", "0"])[1]
            self.assertIsNone(json.loads(out)["workloads"]["prose"]["runs"][0]["server_generate_tok_s"])
        finally:
            server.shutdown()
            server.server_close()

    def test_turns_send_the_reply_back_and_see_what_the_cache_lost(self):
        server = serve(reply_tokens=30, reasoning_tokens=20)
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            code, out, err = run(["--url", url, "--runs", "1", "--workloads", "turns", "--model", "m", "--warmup", "0"])
            self.assertEqual(code, 0, err)
            r = json.loads(out)["workloads"]["turns"]["runs"][0]
            first, second = server.requests[0], server.requests[1]
            # Turn 2: turn 1's messages, the reply with its thought and its call, and the tool's answer.
            self.assertEqual(second["messages"][:-2], first["messages"])
            sent, tool = second["messages"][-2:]
            self.assertEqual(sent["reasoning_content"].split(), [f"r{i}" for i in range(20)])
            self.assertEqual(sent["tool_calls"][0]["function"]["name"], "write_file")
            self.assertEqual(tool["role"], "tool")
            self.assertEqual(tool["tool_call_id"], sent["tool_calls"][0]["id"])
            self.assertEqual(second["max_tokens"], 1)
            self.assertEqual(r["turn1_completion_tokens"], 50)
            self.assertEqual(r["reuse_share"], 1.0)
            # Without the thought, the cache breaks where it began: the reply after it is read again.
            server.requests.clear()
            code, out, err = run(["--url", url, "--runs", "1", "--workloads", "turns", "--model", "m", "--warmup", "0", "--drop-reasoning"])
            self.assertEqual(code, 0, err)
            self.assertNotIn("reasoning_content", server.requests[1]["messages"][-2])
            r = json.loads(out)["workloads"]["turns"]["runs"][0]
            self.assertLess(r["reuse_share"], 1.0)
            self.assertGreaterEqual(r["turn2_reread_tokens"], 50)
            self.assertTrue(json.loads(out)["drop_reasoning"])
        finally:
            server.shutdown()
            server.server_close()

    def test_turn_scenarios_change_turn_2_as_named_and_report_what_was_read(self):
        def turns(server, scenario, extra=()):
            server.requests.clear()
            url = f"http://127.0.0.1:{server.server_address[1]}"
            code, out, err = run(["--url", url, "--runs", "1", "--workloads", f"turns_{scenario}", "--model", "m", "--warmup", "0", *extra])
            self.assertEqual(code, 0, err)
            return json.loads(out)["workloads"][f"turns_{scenario}"]["runs"][0]

        whole = fake.serve(reply_tokens=30, reasoning_tokens=20)
        one_slot = fake.serve(reply_tokens=30, reasoning_tokens=20, slots=1)
        try:
            # side: a title request under the same system message between the turns. A cache that keeps it all
            # serves turn 2 in full; one that keeps one conversation has lost turn 1 to the side request.
            r = turns(whole, "side")
            first, side, second = whole.requests
            self.assertEqual(side["messages"], [first["messages"][0], {"role": "user", "content": bench.SIDE_REQUEST}])
            self.assertEqual(side["max_tokens"], 16)
            self.assertEqual(second["messages"][: len(first["messages"])], first["messages"])
            self.assertEqual(r["reuse_share"], 1.0)
            self.assertEqual(r["turn2_read_tokens"], r["turn2_prompt_tokens"] - r["turn2_cached_tokens"])
            lost = turns(one_slot, "side")
            self.assertLess(lost["reuse_share"], 0.5)
            self.assertGreater(lost["turn2_reread_tokens"], 50)
            # edit: a sentence in the middle of the first user message; what follows it is read again.
            r = turns(whole, "edit", ["--context-records", "40"])
            first, second = whole.requests
            user = second["messages"][1]["content"]
            self.assertIn(bench.EDIT_NOTE, user)
            self.assertNotEqual(user, first["messages"][1]["content"])
            self.assertEqual(user.replace("\n" + bench.EDIT_NOTE, "", 1), first["messages"][1]["content"])
            self.assertGreater(r["turn2_cached_tokens"], 0)
            self.assertLess(r["reuse_share"], 1.0)
            self.assertGreaterEqual(r["turn2_reread_tokens"], 50)
            # sysline: a line before the system message; almost nothing is served.
            r = turns(whole, "sysline")
            first, second = whole.requests
            self.assertEqual(second["messages"][0]["content"], bench.SYSTEM_LINE + "\n" + first["messages"][0]["content"])
            self.assertLessEqual(r["turn2_cached_tokens"], 1)
        finally:
            for s in (whole, one_slot):
                s.shutdown()
                s.server_close()

    def test_draft_counters_are_recorded(self):
        server = serve(reply_tokens=10, drafts=True)
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            code, out, err = run(["--url", url, "--runs", "2", "--workloads", "copy", "--model", "m"])
            self.assertEqual(code, 0, err)
            w = json.loads(out)["workloads"]["copy"]
            self.assertEqual(w["runs"][0]["drafts"], {"draft_n": 10, "draft_n_accepted": 5})
            self.assertEqual(w["runs"][0]["draft_accept_rate"], 0.5)
            self.assertEqual(w["summary"]["draft_accept_rate"]["median"], 0.5)
        finally:
            server.shutdown()
            server.server_close()

    def test_no_usage_gives_null_rates(self):
        server = serve(reply_tokens=5, no_usage=True)
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            code, out, err = run(["--url", url, "--runs", "1", "--workloads", "prose", "--model", "m"])
            self.assertEqual(code, 0, err)
            r = json.loads(out)["workloads"]["prose"]["runs"][0]
            self.assertIsNone(r["prompt_tok_s"])
            self.assertIsNone(r["generate_tok_s"])
            self.assertIn("no usage", err)
        finally:
            server.shutdown()
            server.server_close()

    def test_api_key(self):
        server = serve(reply_tokens=3, key="test-key")
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            code, _, err = run(["--url", url, "--runs", "1", "--workloads", "prose"])
            self.assertEqual(code, 1)
            self.assertIn("401", err)
            os.environ["BENCH_TEST_KEY"] = "test-key"
            try:
                code, _, err = run(["--url", url, "--runs", "1", "--workloads", "prose", "--api-key-env", "BENCH_TEST_KEY"])
            finally:
                del os.environ["BENCH_TEST_KEY"]
            self.assertEqual(code, 0, err)
        finally:
            server.shutdown()
            server.server_close()

    def test_no_server(self):
        code, _, err = run(["--url", "http://127.0.0.1:9", "--runs", "1", "--model", "m", "--timeout", "5"])
        self.assertEqual(code, 1)
        self.assertIn("error", err)



ORACLE = HERE.parent / "tests" / "fixtures" / "oracle.json"


class CompletionEndpointTest(unittest.TestCase):
    """--endpoint completion: the prompt rendered here, tokenized by the server, sent as ids to /completion."""

    def setUp(self):
        self.server = serve(prompt_tok_s=4000.0, generate_tok_s=200.0, reply_tokens=40, drafts=True)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_every_workload_runs_through_completion(self):
        code, out, err = run(
            ["--url", self.url, "--runs", "2", "--workloads", "prose,code,copy,long,mixed", "--long-records", "300", "--tag", "t", "--endpoint", "completion", "--temperature", "1.0", "--top-k", "20", "--samplers", "top_k,temperature"]
        )
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual(result["endpoint"], "completion")
        sent = [b for b in self.server.requests if "prompt" in b]
        # One warm-up, two requests a run, and one that reads the tools' block ahead of `copy` and of `mixed`: every one
        # went to /completion, none to the chat path.
        self.assertEqual(len(sent), len(self.server.requests))
        self.assertEqual(len(sent), 1 + 5 * 2 * 2 + 2)
        self.assertTrue(all(b["stream"] and b["seed"] == 1 and b["temperature"] == 1.0 and b["top_k"] == 20 for b in sent))
        self.assertEqual(sent[1]["samplers"], ["top_k", "temperature"])
        self.assertEqual([b["n_predict"] for b in sent[1:5]], [1, 512, 1, 512])
        vocab = self.server.vocab
        for name, w in result["workloads"].items():
            for r in w["runs"]:
                # Only what comes before the tag is cached: the effort turn and "<|im_start|> system Request" (12
                # fake tokens), with the tools block in it 99.
                self.assertLessEqual(r["cached_tokens"], 99 if name in ("copy", "mixed") else 12, name)
                # The thought's end, 40 words, and the stop token, which is not counted.
                self.assertEqual(r["completion_tokens"], 41 + (6 if name in ("copy", "mixed") else 0), name)
                self.assertIsNotNone(r["server_generate_tok_s"], name)
                self.assertEqual(r["drafts"]["draft_n"], r["completion_tokens"] + 1, name)
                if name != "long":
                    # A token less than the reply has, for the prompt-only request made one, over the time of all the
                    # others and of the stop token.
                    made = r["completion_tokens"]
                    self.assertAlmostEqual(r["generate_tok_s"], (made - 1) / (made / 200), delta=0.1, msg=name)
        copy_run = result["workloads"]["copy"]["runs"][0]
        self.assertEqual((copy_run["tool_calls"], copy_run["finish_reason"]), (1, "tool_calls"))
        self.assertEqual(result["workloads"]["prose"]["runs"][0]["finish_reason"], "stop")
        # The tools block is in the copy prompt, and the thought stays open in the mixed one.
        copy_prompt = sent[1 + 2 * 2 * 2 + 1]["prompt"]  # after the warm-up, prose and code
        self.assertIn(vocab["<tools>"], copy_prompt)
        self.assertEqual(sent[-1]["prompt"][-1], vocab["<think>"])

    def test_turns_send_the_ids_back_as_they_came(self):
        code, out, err = run(["--url", self.url, "--runs", "1", "--workloads", "turns", "--warmup", "0", "--endpoint", "completion"])
        self.assertEqual(code, 0, err)
        r = json.loads(out)["workloads"]["turns"]["runs"][0]
        first, second = self.server.requests
        kept = self.server.ids_kept[0]
        self.assertEqual(second["prompt"][: len(kept)], kept)
        tail = second["prompt"][len(kept) :]
        v = self.server.vocab
        # Turn 1's reply ended on its stop token; after it come the tool's answer and the generation prompt.
        # (The fake tokenizer gives whitespace no ids.)
        self.assertEqual(kept[-1], v["<|im_end|>"])
        words = [v[w] for w in bench.TOOL_RESULT.split()]
        self.assertEqual(tail, [v["<|im_start|>"], v["tool"]] + words + [v["<|im_end|>"], v["<|im_start|>"], v["assistant"], v["<think>"]])
        self.assertEqual(second["n_predict"], 1)
        self.assertEqual(r["turn1_tool_calls"], 1)
        self.assertEqual(r["reuse_share"], 1.0)
        self.assertEqual(r["turn2_reread_tokens"], 0)

    def test_drop_reasoning_needs_the_chat_endpoint(self):
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                bench.parse_args(["--endpoint", "completion", "--drop-reasoning"])

    def test_the_rendered_control_tokens_follow_the_reference(self):
        """The order of every control token in the reference encoder's ids (tests/fixtures/oracle.json) for each
        text-only conversation. The data between them needs the real tokenizer: see bench/README.md."""
        oracle = json.loads(ORACLE.read_text())
        control = {248045: "<|im_start|>", 248046: "<|im_end|>", 248068: "<think>", 248069: "</think>", 248058: "<tool_call>", 248059: "</tool_call>"}
        pattern = fake.CONTROL
        checked = 0
        for case in oracle["cases"]:
            try:
                segs = bench.render_segments(case["messages"], case["tools"] or [], case["effort"])
            except ValueError:
                continue  # pictures
            mine = [m for text, special in segs if special for m in pattern.findall(text)]
            reference = [control[i] for i in case["ids"] if i in control]
            self.assertEqual(mine, reference, case["id"])
            checked += 1
        self.assertGreaterEqual(checked, 30)


if __name__ == "__main__":
    unittest.main()
