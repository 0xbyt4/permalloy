"""Tests of bench/profile_rows.py: python3 -I bench/test_profile_rows.py"""

import contextlib
import importlib.util
import io
import os
import pathlib
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("profile_rows", pathlib.Path(__file__).resolve().parent / "profile_rows.py")
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)

PROFILE = """request 1: 50 prompt tokens (0 cached) at 100 tok/s, 8 generated at 10.0 tok/s, 1 of 1 drafts came (0 of 0 that repeat the text)
forwards (rows 2): 2, 30.000 ms of GPU each
  big.weight                    10.0 calls  20.000 ms  66.7%
  small                         20.0 calls  10.000 ms  33.3%
forwards (chunk_small 8192): 1, 100.000 ms of GPU each
  big.weight                    10.0 calls  90.000 ms  90.0%
request 2: 50 prompt tokens (0 cached) at 100 tok/s, 8 generated at 10.0 tok/s, 1 of 1 drafts came (0 of 0 that repeat the text)
forwards (rows 2): 2, 40.000 ms of GPU each
  big.weight                    10.0 calls  30.000 ms  75.0%
  small                         20.0 calls  10.000 ms  25.0%
forwards (rows 4): 1, 60.000 ms of GPU each
  big.weight                    10.0 calls  44.000 ms  73.3%
  small                         20.0 calls  16.000 ms  26.7%
"""

TIMING = """timing decode rows 2: 3 forwards, ms each: gpu 10.000 wait 10.100
timing decode rows 2: 1 forwards, ms each: gpu 14.000 wait 14.100
timing decode rows 4: 2 forwards, ms each: gpu 20.000 wait 20.100
"""


class ProfileRowsTest(unittest.TestCase):
    def test_tables_weight_requests_by_forwards_and_skip_other_programs(self):
        t = pr.profile_tables(PROFILE.splitlines())
        self.assertEqual(sorted(t), [2, 4])
        self.assertEqual(t[2]["forwards"], 4)
        self.assertAlmostEqual(t[2]["ms"], 35.0)
        self.assertAlmostEqual(t[2]["names"]["big.weight"][1], 25.0)
        self.assertAlmostEqual(t[2]["names"]["big.weight"][0], 10.0)
        only = pr.profile_tables(PROFILE.splitlines(), request=1)
        self.assertEqual(sorted(only), [2])
        self.assertAlmostEqual(only[2]["names"]["big.weight"][1], 20.0)

    def test_scaled_to_the_real_time_keeps_shares(self):
        real = pr.real_times(TIMING.splitlines())
        self.assertAlmostEqual(real[2], 11.0)
        self.assertAlmostEqual(real[4], 20.0)
        t, k = pr.scaled(pr.profile_tables(PROFILE.splitlines()), real)
        self.assertAlmostEqual(k[2], 11.0 / 35.0)
        self.assertAlmostEqual(sum(ms for _, ms in t[2]["names"].values()), 11.0)
        self.assertAlmostEqual(t[4]["names"]["small"][1], 16.0 / 3)

    def test_added_ms_a_row(self):
        rows, counts = pr.table(pr.profile_tables(PROFILE.splitlines()))
        self.assertEqual(counts, [2, 4])
        added = {name: a for name, _, a in rows}
        self.assertAlmostEqual(added["big.weight"], (44.0 - 25.0) / 2)
        self.assertAlmostEqual(added["small"], (16.0 - 10.0) / 2)
        self.assertEqual(rows[0][0], "big.weight")

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            prof, tim = os.path.join(d, "p.log"), os.path.join(d, "t.log")
            with open(prof, "w") as f:
                f.write(PROFILE)
            with open(tim, "w") as f:
                f.write(TIMING)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(pr.main([prof, tim, "--rows", "2-4"]), 0)
            text = out.getvalue()
            self.assertIn("rows 2: profile times scaled by 0.314", text)
            self.assertIn("ms/row", text)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pr.main([prof, "--rows", "7-8"]), 1)


if __name__ == "__main__":
    unittest.main()
