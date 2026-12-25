"""What permalloy says and how it exits when it cannot start. It needs the product build, but no model and no GPU.

./build.sh && python3 -I -B tests/test_start.py
"""

import http.client
import json
import os
import pathlib
import signal
import socket
import struct
import subprocess
import tempfile
import time
import unittest

BINARY = pathlib.Path(__file__).resolve().parent.parent / "out" / "permalloy"
GONE = "/nowhere/model.gguf"  # opened only once the command line, the files beside it and the port are taken


def run(*args, **env):
    kept = {k: v for k, v in os.environ.items() if not k.startswith("PERMALLOY_")}
    # An empty home: no test looks through the packs of whoever runs it.
    with tempfile.TemporaryDirectory() as home:
        return subprocess.run(
            [BINARY, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, env={**kept, "HOME": home, **env}
        )


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


class Start(unittest.TestCase):
    def test_help_is_whole_wherever_it_stands(self):
        for args in (["--help"], ["-h"], ["help"], [GONE, "--port", "--help"]):
            r = run(*args)
            self.assertEqual((r.returncode, r.stderr), (0, ""), args)
            self.assertTrue(r.stdout.startswith("usage: permalloy"))
            self.assertIn("Exit status:", r.stdout)

    def test_a_wrong_command_line_names_what_is_wrong(self):
        for args, says in (
            (["--prot", "1"], "there is no option `--prot`"),
            (["--ctx=4096"], "a value goes after a space"),
            ([GONE, "--port"], "`--port` needs a value"),
            ([GONE, "--port", "0"], "from 1 to 65535, not `0`"),
            ([GONE, "--port", "65536"], "from 1 to 65535, not `65536`"),
            ([GONE, "--ctx", "0"], "`--ctx` takes a whole number from 1 "),
            ([GONE, "--ctx", "18446744073709551615"], "`--ctx` takes a whole number"),
            ([GONE, "--ctx", "128k"], "not `128k`"),
            ([GONE, "--slots", "5"], "from 1 to 4, not `5`"),
            ([GONE, "--draft-rows", "3"], "from 1 to 2, not `3`"),
            ([GONE, "--profile", "quick"], "`fast` or `exact`, not `quick`"),
            ([GONE, "--accept", "0"], "above 0 and at most 1"),
            ([GONE, "--conversations", ""], "`--conversations` takes a folder"),
            ([GONE, "--bend", "1"], "a number above 1"),
            ([GONE, "--profile", "exact", "--bend", "4"], "--bend changes the model's output"),
            ([GONE, "--profile", "exact", "--accept", "0.5"], "--accept below 1 changes"),
            ([GONE, "--profile", "exact", "--weights", "x"], "--weights changes"),
            ([GONE, "other.gguf"], "one model at a time"),
            (["dump"], "`permalloy dump` takes MODEL.gguf"),
            (["models", "x"], "`permalloy models` takes no arguments"),
            (["logits", "a", "b", "many"], "`ROWS` takes a whole number"),
            (["/nowhere/folder/"], "not of a .gguf file"),
            (["/nowhere/m-00002-of-00002.gguf"], "is not the first file of its model"),
        ):
            r = run(*args)
            self.assertEqual(r.returncode, 2, args)
            self.assertIn(says, r.stderr, args)
            self.assertIn("permalloy --help", r.stderr)
            self.assertLess(len(r.stderr.splitlines()), 4, "the reason must not drown in the usage")

    def test_a_file_an_option_names_is_missed_before_the_load(self):
        for option in ("--mmproj", "--weights"):
            r = run(GONE, option, "/nowhere/file", "--port", free_port())
            self.assertEqual(r.returncode, 1)
            self.assertIn(f"{option}: cannot open /nowhere/file\n", r.stderr)
            # The last line is Zig's own, which the programs that start permalloy read.
            self.assertEqual(r.stderr.splitlines()[-1], "error: FileNotFound")
            self.assertNotIn("loading", r.stdout)

    def test_a_folder_for_conversations_is_made_private_and_an_unfit_one_refused_before_the_load(self):
        with tempfile.TemporaryDirectory() as root:
            kept = os.path.join(root, "a", "kept")
            r = run(GONE, "--conversations", kept, "--port", free_port())
            self.assertNotIn("--conversations", r.stderr)
            self.assertEqual(os.stat(kept).st_mode & 0o777, 0o700)
            os.chmod(kept, 0o770)
            r = run(GONE, "--conversations", kept, "--port", free_port())
            self.assertEqual(r.returncode, 1)
            self.assertIn("no other account may write to", r.stderr)
            self.assertNotIn("loading", r.stdout)
            r = run(GONE, "--conversations", str(BINARY), "--port", free_port())
            self.assertIn("cannot be made or opened as a folder", r.stderr)

    def test_told_to_end_while_it_loads_a_server_that_keeps_conversations_ends_with_0_and_leaves_their_files(self):
        with tempfile.TemporaryDirectory() as folder:
            model = os.path.join(folder, "model.gguf")
            os.mkfifo(model)
            kept = os.path.join(folder, "kept")
            os.mkdir(kept, 0o700)
            for name in ("conversation-0", "conversation-0.part"):
                with open(os.path.join(kept, name), "w") as f:
                    f.write("x")
            for told in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                port = int(free_port())
                server = subprocess.Popen([BINARY, model, "--conversations", kept, "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                          preexec_fn=lambda: signal.signal(told, signal.SIG_DFL))  # Tests in the background may have it ignored.
                try:
                    self.ask(port, "GET", {}, wait=True)
                    r = run(GONE, "--conversations", kept, "--port", free_port())
                    self.assertIn("in use by another permalloy", r.stderr)
                    server.send_signal(told)
                    self.assertEqual(server.wait(10), 0)
                finally:
                    server.kill()
                    server.communicate()
                self.assertEqual(os.listdir(kept), ["conversation-0"])

    def test_a_model_in_a_folder_named_after_a_part_is_taken(self):
        r = run("/nowhere/m-00002-of-00002/model.gguf", "--port", free_port())
        self.assertEqual(r.returncode, 1, r.stderr)

    def test_a_port_in_use_is_named(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            port = s.getsockname()[1]
            r = run(GONE, "--port", str(port))
        self.assertEqual(r.returncode, 1)
        self.assertIn(f"port {port} is taken", r.stderr)
        self.assertNotIn("loading", r.stdout)

    def test_a_setting_only_the_bench_build_reads_is_said_to_do_nothing(self):
        r = run(GONE, "--port", free_port(), PERMALLOY_ROWS="4", PERMALLOY_NO_WARM="1")
        self.assertIn("PERMALLOY_ROWS is set, but only the bench build reads it", r.stderr)
        self.assertNotIn("PERMALLOY_NO_WARM", r.stderr)

    def test_a_dump_prints_no_control_characters_of_the_file(self):
        def text(s):
            return struct.pack("<Q", len(s)) + s

        evil = b"n\x1b]0;t\x07\xc2\x9b2J"
        head = b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + text(evil) + struct.pack("<I", 8) + text(evil)
        head += text(evil) + struct.pack("<IQIQ", 1, 1, 0, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.gguf")
            with open(path, "wb") as f:
                f.write(head.ljust(-(-len(head) // 32) * 32, b"\0") + bytes(4))
            r = run("dump", path)
        name = "n?]0;t??2J"
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith(f'{name} = "{name}"\n{name} [1] f32 '), repr(r.stdout))

    def test_while_it_loads_a_request_gets_a_503_and_a_refused_one_its_reason(self):
        # A pipe that nobody writes to for a model: the load waits at its first open, and the API answers.
        with tempfile.TemporaryDirectory() as folder:
            model = os.path.join(folder, "model.gguf")
            os.mkfifo(model)
            port = int(free_port())
            server = subprocess.Popen([BINARY, model, "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                self.assertEqual(self.ask(port, "GET", {}, wait=True), (503, "Loading model"))
                self.assertEqual(self.ask(port, "POST", {"Content-Type": "text/plain"})[0], 415)
                self.assertEqual(self.ask(port, "GET", {"Host": "example.com"})[0], 403)
            finally:
                server.kill()
                server.wait()

    def ask(self, port, method, headers, wait=False):
        """The status and the error's message; `wait`: for the server to listen."""
        end = time.monotonic() + 30
        while True:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request(method, "/health", headers=headers)
                r = conn.getresponse()
                return r.status, json.loads(r.read())["error"]["message"]
            except ConnectionRefusedError:
                if not wait or time.monotonic() > end:
                    raise
                time.sleep(0.05)
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
