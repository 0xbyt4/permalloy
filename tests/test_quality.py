"""Model-free tests of tests/quality.py: python3 -I tests/test_quality.py"""

import importlib.util
import pathlib
import random
import unittest

spec = importlib.util.spec_from_file_location("quality", pathlib.Path(__file__).resolve().parent / "quality.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


def normed(weights):
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


class QualityTest(unittest.TestCase):
    def test_the_exact_rule_draws_from_p(self):
        rng = random.Random(3)
        for _ in range(200):
            p = normed({t: rng.random() ** 3 for t in range(12)})
            q = normed({t: rng.random() ** 3 for t in rng.sample(range(16), 6)})
            draft = rng.choice(list(q))
            self.assertLess(quality.tv(quality.lenient_draw(p, q, draft, 1.0), p), 1e-9)

    def test_lenient_moves_mass_to_the_draft(self):
        # A copied draft (q all on token 0) with p(0) = 0.3, held to half: it stands with 0.6, else token 1.
        drawn = quality.lenient_draw({0: 0.3, 1: 0.7}, {0: 1.0}, 0, 0.5)
        self.assertAlmostEqual(drawn[0], 0.6)
        self.assertAlmostEqual(drawn[1], 0.4)
        self.assertAlmostEqual(quality.tv(drawn, {0: 0.3, 1: 0.7}), 0.3)

    def test_a_draft_outside_the_candidates_never_stands(self):
        drawn = quality.lenient_draw({0: 0.5, 1: 0.5}, {7: 1.0}, 7, 0.5)
        self.assertAlmostEqual(drawn[0], 0.5)
        self.assertAlmostEqual(drawn[1], 0.5)

    def test_report_holds_repeats_and_copies_to_all_of_q(self):
        lines = [
            "pq 0 3e-01 1e+00 3e-01 1 2",
            "pqd 1 0 p 0:0.30000 1:0.70000 q 0:1.00000",
            "pq 0 3e-01 1e+00 3e-01 0 20",
            "pqd 2 0 p 0:0.30000 1:0.70000 q 0:1.00000",
            "pq 1 3e-01 1e+00 3e-01 0 2",
            "pqd 1 0 p 0:0.30000 1:0.70000 q 0:1.00000",
            "timing tokens: unrelated",
        ]
        r = quality.lenient_report(lines)
        # A head draft held to half; a head draft past a long repeat and a copied draft held to all of q.
        self.assertEqual(r["rows"], 3)
        self.assertEqual((r["head_rows"], r["copied_rows"]), (2, 1))
        self.assertAlmostEqual(r["tv_mean"], 0.1)
        self.assertAlmostEqual(r["tv_max"], 0.3)
        self.assertAlmostEqual(r["copied_tv_mean"], 0.0)
        self.assertAlmostEqual(r["stood_share"], 1 / 3)
        self.assertAlmostEqual(r["stand_chance_mean"], 0.4)
        # The first head draft goes on with a repeat of 2: lenient there adds 0.3 towards the repeat.
        self.assertEqual(r["head_in_repeat_rows"], 2)
        self.assertAlmostEqual(r["head_in_repeat_tv_sum"], 0.3)

    def test_lenient_moves_exactly_the_chance_it_adds(self):
        rng = random.Random(7)
        for _ in range(300):
            p = normed({t: rng.random() ** 3 for t in range(12)})
            q = normed({t: rng.random() ** 3 for t in rng.sample(range(16), 6)})
            gain = quality.acceptance(p, q, 0.5, ("lenient",)) - quality.acceptance(p, q, 0.5, ("exact",))
            self.assertAlmostEqual(quality.tv(quality.lenient_draw(p, q, next(iter(q)), 0.5), p), gain, places=9)
            bounded = quality.acceptance(p, q, 0.5, ("bound", 0.02)) - quality.acceptance(p, q, 0.5, ("exact",))
            self.assertAlmostEqual(bounded, min(gain, 0.02), places=9)

    def test_rules_report(self):
        # Row 1: a head draft (p 0.3 under q 1.0); row 2: a copied one, exact under every rule.
        lines = [
            "pq 0 3e-01 1e+00 3e-01 1 0",
            "pqd 1 0 p 0:0.30000 1:0.70000 q 0:1.00000",
            "pq 1 3e-01 1e+00 3e-01 0 0",
            "pqd 2 0 p 0:0.30000 1:0.70000 q 0:1.00000",
        ]
        rules = {r["rule"]: r for r in quality.rules_report(lines)}
        self.assertAlmostEqual(rules["exact"]["tokens_a_forward"], 1 + 0.3 + 0.3 * 0.3)
        self.assertAlmostEqual(rules["lenient"]["tokens_a_forward"], 1 + 0.6 + 0.6 * 0.3)
        self.assertAlmostEqual(rules["lenient"]["tv_mean"], 0.15)
        self.assertAlmostEqual(rules["bound 0.1"]["stand_chance"], (0.4 + 0.3) / 2)
        self.assertAlmostEqual(rules["from 0.3"]["stand_chance"], (0.6 + 0.3) / 2)

    def test_compare_logits(self):
        exact = quality.parse_logits("0 5 1:-0.1 2:-2.5 3:-3.0 4:-4.0 6:-5.0\n1 1 2:-0.2 1:-1.8 3:-3.0 4:-4.0 6:-5.0\nload 3 ms\n")
        same = quality.compare_logits(exact, exact)
        self.assertEqual((same["positions"], same["pick_changed"]), (2, 0))
        self.assertAlmostEqual(same["kl_top5_mean"], 0.0)
        other = quality.parse_logits("0 5 2:-0.5 1:-0.9 3:-3.0 4:-4.0 6:-5.0\n1 1 2:-0.2 1:-1.8 3:-3.0 4:-4.0 6:-5.0\n")
        r = quality.compare_logits(exact, other)
        self.assertEqual(r["pick_changed"], 1)
        self.assertAlmostEqual(r["pick_gap_max"], 0.8)
        self.assertGreater(r["kl_top5_mean"], 0)

    def test_widetwin(self):
        lines = ["widetwin 10 0 1 1e-03 2e-04 5 5 0.5", "widetwin 11 1 0 5e-02 3e-02 6 7 0.01", "other"]
        r = quality.widetwin_report(lines)
        self.assertEqual((r["rows"], r["pick_changed"]), (2, 1))
        self.assertAlmostEqual(r["kl_max"], 0.03)


if __name__ == "__main__":
    unittest.main()
