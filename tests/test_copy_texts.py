"""tests/copy_texts.py and tests/copy_speed.py without a model: the edits, the texts' form, and a run against a stand-in."""
import contextlib
import http.server
import io
import json
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copy_speed
import copy_texts as texts


class CopyTextsTest(unittest.TestCase):
    def test_pieces_hold_the_text(self):
        text = "def name_one(a, 42):\n    return  'x' + extraordinarily_long\n\n"
        self.assertEqual("".join(texts.pieces(text)), text)
        self.assertEqual(texts.tokens(text), texts.tokens(text))

    def test_rename_takes_whole_words(self):
        self.assertEqual(texts.rename(["count counts count"], "count", "n"), ["n counts n"])

    def test_every_case_begins_with_its_prompt_and_is_the_same_each_time(self):
        def written():
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                texts.main([os.path.join(texts.ROOT, "tests/faults.py")])
            return out.getvalue().splitlines()
        lines = written()
        self.assertEqual(lines, written())
        heads = [line.split() for line in lines[::2]]
        self.assertEqual(heads[0][0], "same")
        self.assertGreater(len(heads), 9)
        prompt = lines[1].split()[: int(heads[0][1])]
        for (_, n, total), ids in zip(heads, lines[1::2]):
            ids = ids.split()
            self.assertEqual(len(ids), int(total))
            self.assertEqual(ids[: int(n)], prompt)

    def test_wrong_lines(self):
        self.assertEqual(copy_speed.wrong(["a", "b", "c"], ["a", "b", "c"]), 0)
        self.assertEqual(copy_speed.wrong(["a", "b", "c"], ["a", "x", "c", "d"]), 2)
        self.assertEqual(copy_speed.code("Here:\n```zig\na\nb\n```\n"), ["a", "b"])

    def test_a_run_against_a_server_that_gives_the_file_back(self):
        class Echo(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                content = body["messages"][0]["content"]
                reply = {"choices": [{"message": {"content": content[content.index("```"):]}}],
                         "timings": {"predicted_n": 100, "predicted_ms": 200.0, "predicted_per_second": 500.0}}
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass
        server = http.server.HTTPServer(("127.0.0.1", 0), Echo)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            copy_speed.main(["--url", f"http://127.0.0.1:{server.server_port}"])
        server.shutdown()
        server.server_close()
        lines = out.getvalue().splitlines()
        self.assertIn(", 0 of", next(line for line in lines if line.startswith("same")))
        self.assertNotIn(", 0 of", next(line for line in lines if line.startswith("rename")))
        self.assertEqual([line.split()[0] for line in lines[-3:]], ["same", "rename", "blocks"])


if __name__ == "__main__":
    unittest.main()
