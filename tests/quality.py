"""What the lossy parts of the fast profile cost in quality, measured against the exact model.

    python3 -I tests/quality.py logits <permalloy-bench> <model.gguf> <ids file> [rows]
    python3 -I tests/quality.py pq <server log>
    python3 -I tests/quality.py rules <server log>
    python3 -I tests/quality.py widetwin <server log>

`logits` runs the bench build's `logits` tool over the same token ids (teacher forcing, `rows` tokens a forward,
5 by default) once as the exact model and once for each numeric part of fast (the output head requantized to
q4_1, the dense tiles that round activations to halfs, then both), and compares each run's top 5 with the exact
run's: how often the pick changes, how far the pick's log-probability moves, and a lower bound of the KL divergence
over the tokens both top 5 lists hold. Its ids file holds token ids separated by spaces (from the server's
`POST /tokenize`). It loads the model once per run, one run at a time.

`pq` reads a server log written with PERMALLOY_PQLOG=1 (bench build, `--profile fast --accept 0.5`) and computes, for each verified draft, the
distribution the lenient acceptance rule actually draws from against the model's own (`sample.zig`
`speculateAt`), and their total variation distance. The exact rule gives 0, and so do copied drafts, which fast
holds to the exact rule. No model run is needed beyond the one
that wrote the log.

`rules` reads the same log and compares acceptance rules on its rows: the exact rule, lenient 0.5, lenient with a
bound on the distance (PERMALLOY_LENIENT_TV, `sample.zig` `boundedStand`) and lenient only for drafts the row gives at
least a chance. For each: how often a draft stands, how far the row's draw is from the model's (for these rules
the distance is exactly the chance they add), and the tokens a forward would bring against lenient 0.5's.

`widetwin` reads a server log written with PERMALLOY_WIDE_TWIN=1 (bench build) and sums its per-row comparison of
wide copy rounds against the row family: how often the pick differs, and the KL divergence.
"""

import math
import os
import subprocess
import sys

# The lenient rule of `--accept 0.5`, and the repeat from which the fast profile holds a draft to the exact rule.
LENIENT = 0.5
REPEAT_RUN = 16
# The fast profile's lossy settings as bench knobs (src/model.zig speed_profile; docs/TUNING.md).
NUMERIC = [
    ("output head q4_1", {"PERMALLOY_REPACK": "out=q4_1"}),
    ("dense tiles from 3 rows", {"PERMALLOY_TILE": "attn_qkv_gate,attn_q.,output.weight", "PERMALLOY_TILE_MIN": "3"}),
    (
        "both",
        {"PERMALLOY_REPACK": "out=q4_1", "PERMALLOY_TILE": "attn_qkv_gate,attn_q.,output.weight", "PERMALLOY_TILE_MIN": "3"},
    ),
]


def parse_logits(text):
    """The `logits` tool's lines `<position> <id> <token>:<logprob> x5`, as [(position, [(token, logprob)])]."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3 or ":" not in parts[2]:
            continue
        rows.append((int(parts[0]), [(int(c.split(":")[0]), float(c.split(":")[1])) for c in parts[2:]]))
    return rows


def compare_logits(exact, other):
    """Pick changes, |d logprob| of the exact pick, and the KL(exact || other) over the tokens both top lists
    hold, renormalized there (a lower bound of the KL over the vocabulary's shared mass)."""
    by_pos = dict(other)
    flips, gaps, kls, n = 0, [], [], 0
    for pos, cands in exact:
        mine = by_pos.get(pos)
        if mine is None:
            continue
        n += 1
        flips += cands[0][0] != mine[0][0]
        theirs = dict(mine)
        pick, lp = cands[0]
        if pick in theirs:
            gaps.append(abs(theirs[pick] - lp))
        shared = [(t, l) for t, l in cands if t in theirs]
        if shared:
            pa = [math.exp(l) for _, l in shared]
            pb = [math.exp(theirs[t]) for t, _ in shared]
            sa, sb = sum(pa), sum(pb)
            kls.append(sum(a / sa * math.log((a / sa) / (b / sb)) for a, b in zip(pa, pb) if a > 0 and b > 0))
    return {
        "positions": n,
        "pick_changed": flips,
        "pick_changed_share": flips / n if n else 0.0,
        "pick_gap_mean": sum(gaps) / len(gaps) if gaps else 0.0,
        "pick_gap_max": max(gaps) if gaps else 0.0,
        "kl_top5_mean": sum(kls) / len(kls) if kls else 0.0,
    }


def run_logits(binary, model, ids_path, rows, env):
    full = dict(os.environ)
    for k in list(full):
        if k.startswith("PERMALLOY_"):
            del full[k]
    full.update(env)
    out = subprocess.run([binary, "logits", model, ids_path, str(rows)], capture_output=True, text=True, check=True, env=full)
    return parse_logits(out.stdout)


def lenient_draw(p, q, draft, held):
    """The distribution a verified row's token is drawn from under `speculateAt` with `held`: p and q map token to
    chance (p over the row's candidates), `draft` was drawn from q. Returns the token -> chance map."""
    stand = {}
    for d, qd in q.items():
        if qd <= 0:
            continue
        pd = p.get(d)
        if pd is None:
            stand[d] = 0.0
            continue
        bar = qd * held
        stand[d] = 1.0 if pd >= bar else pd / bar
    out = {t: q.get(t, 0.0) * stand.get(t, 0.0) for t in p}
    rejected = 1.0 - sum(qd * stand[d] for d, qd in q.items() if qd > 0)
    rest = {t: max(0.0, pt - q.get(t, 0.0)) for t, pt in p.items()}
    total = sum(rest.values())
    if rejected > 0:
        if total > 0:
            for t, r in rest.items():
                out[t] += rejected * r / total
        else:
            # speculateAt takes the draft's own index, or the first candidate when the draft is none of them.
            fallback = draft if draft in p else next(iter(p))
            out[fallback] += rejected
    return out


def tv(a, b):
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def parse_pairs(words):
    return {int(w.split(":")[0]): float(w.split(":")[1]) for w in words}


def pq_rows(lines):
    """(copied, repeat, stood, draft, p, q, row) for each `pq` line and the `pqd` line after it."""
    last = None
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "pq" and len(parts) == 7:
            last = (int(parts[1]), int(parts[6]), int(parts[5]))
        elif parts[0] == "pqd" and last is not None and "q" in parts:
            at = parts.index("q")
            yield last[0], last[1], last[2], int(parts[2]), parse_pairs(parts[4:at]), parse_pairs(parts[at + 1 :]), int(parts[1])
            last = None


def lenient_report(lines, lenient=LENIENT, repeat_run=REPEAT_RUN):
    rows = tv_sum = tv_max = extra = stood_sum = stand_sum = 0.0
    by_kind = {0: [0, 0.0], 1: [0, 0.0]}
    in_repeat = [0, 0.0]
    for copied, repeat, stood, draft, p, q, _ in pq_rows(lines):
        # Copied drafts are held to all of q while copy rows are on, as in fast (api.zig speculateAt call); a head
        # draft that goes on with a long repeat of the text too (`sample.share`).
        held = 1.0 if copied or (repeat_run and repeat >= repeat_run) else lenient
        total = sum(p.values())
        if total <= 0:
            continue
        p = {t: v / total for t, v in p.items()}
        drawn = lenient_draw(p, q, draft, held)
        d = tv(drawn, p)
        rows += 1
        tv_sum += d
        tv_max = max(tv_max, d)
        extra += drawn.get(draft, 0.0) - p.get(draft, 0.0)
        # The chance this draft stood, against whether it did: the two means must agree if the log is read right.
        qd = q.get(draft, 0.0)
        stand_sum += 0.0 if draft not in p or qd <= 0 else min(1.0, p[draft] / (qd * held))
        stood_sum += stood
        by_kind[copied][0] += 1
        by_kind[copied][1] += d
        if not copied and 0 < repeat:
            # Head drafts that go on with a repeat of the text: what the lenient rule adds towards repeating.
            in_repeat[0] += 1
            in_repeat[1] += d
    return {
        "rows": int(rows),
        "tv_mean": tv_sum / rows if rows else 0.0,
        "tv_max": tv_max,
        "draft_extra_mean": extra / rows if rows else 0.0,
        "stood_share": stood_sum / rows if rows else 0.0,
        "stand_chance_mean": stand_sum / rows if rows else 0.0,
        "head_rows": by_kind[0][0],
        "head_tv_mean": by_kind[0][1] / by_kind[0][0] if by_kind[0][0] else 0.0,
        "copied_rows": by_kind[1][0],
        "copied_tv_mean": by_kind[1][1] / by_kind[1][0] if by_kind[1][0] else 0.0,
        "head_in_repeat_rows": in_repeat[0],
        "head_in_repeat_tv_sum": in_repeat[1],
    }


def acceptance(p, q, held, rule):
    """The chance that a draft drawn from q stands on a row with distribution p (`speculateAt`), under `rule`:
    ("exact",), ("lenient",), ("bound", most) as PERMALLOY_LENIENT_TV, or ("from", least): lenient only for a draft
    whose p is at least `least`. Its gain over the exact rule is also the distance of the row's draw from p."""
    exact = sum(min(p.get(t, 0.0), qt) for t, qt in q.items())
    if held >= 1 or rule[0] == "exact":
        return exact
    loose = sum(min(qt, p.get(t, 0.0) / held) for t, qt in q.items())
    if rule[0] == "lenient":
        return loose
    if rule[0] == "bound":
        return exact + min(loose - exact, rule[1])
    return sum(min(qt, p.get(t, 0.0) / held) if p.get(t, 0.0) >= rule[1] else min(qt, p.get(t, 0.0)) for t, qt in q.items())


RULES = [("exact",), ("lenient",)] + [("bound", b) for b in (0.01, 0.02, 0.05, 0.1)] + [("from", f) for f in (0.1, 0.2, 0.3)]


def rules_report(lines, lenient=LENIENT, repeat_run=REPEAT_RUN):
    """For each rule in RULES: the mean chance that a verified draft stands, the mean distance (total variation) of
    a verified row's draw from the model's, and the tokens a forward brings, 1 + sum over rows j of the product of
    the mean chances of rows 1..j. A row is logged only behind drafts that stood, so its mean is the chance given it
    was reached; the product treats the rows as independent. The forward's rows do not change with the rule, so
    tokens a forward compare as speeds."""
    by_row = {}
    for copied, repeat, _, draft, p, q, row in pq_rows(lines):
        total = sum(p.values())
        if total <= 0:
            continue
        p = {t: v / total for t, v in p.items()}
        held = 1.0 if copied or (repeat_run and repeat >= repeat_run) else lenient
        by_row.setdefault(row, []).append((p, q, held))
    rows = sorted(by_row)
    count = sum(len(by_row[r]) for r in rows)
    out = []
    for rule in RULES:
        chance = gap = 0.0
        tokens, reach = 1.0, 1.0
        for r in rows:
            exact = [acceptance(p, q, held, ("exact",)) for p, q, held in by_row[r]]
            mine = [acceptance(p, q, held, rule) for p, q, held in by_row[r]]
            chance += sum(mine)
            gap += sum(mine) - sum(exact)
            reach *= sum(mine) / len(mine)
            tokens += reach
        out.append({
            "rule": " ".join(str(x) for x in rule),
            "rows": count,
            "stand_chance": chance / count if count else 0.0,
            "tv_mean": gap / count if count else 0.0,
            "tokens_a_forward": tokens,
        })
    return out


def widetwin_report(lines):
    """`widetwin <pos> <row> <same pick 0/1> <worst> <kl> <wide pick> <row pick> <gap>` lines, summed."""
    n = same = 0
    kls = []
    for line in lines:
        parts = line.split()
        if len(parts) == 9 and parts[0] == "widetwin":
            n += 1
            same += int(parts[3])
            kls.append(float(parts[5]))
    return {
        "rows": n,
        "pick_changed": n - same,
        "kl_mean": sum(kls) / n if n else 0.0,
        "kl_max": max(kls) if kls else 0.0,
    }


def show(name, result):
    print(name + ": " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in result.items()))


def main(argv):
    if len(argv) >= 4 and argv[0] == "logits":
        binary, model, ids_path = argv[1:4]
        rows = int(argv[4]) if len(argv) > 4 else 5
        exact = run_logits(binary, model, ids_path, rows, {})
        for name, env in NUMERIC:
            show(name, compare_logits(exact, run_logits(binary, model, ids_path, rows, env)))
        return 0
    if len(argv) == 2 and argv[0] == "rules":
        with open(argv[1]) as f:
            lines = f.read().splitlines()
        results = rules_report(lines)
        base = next(r["tokens_a_forward"] for r in results if r["rule"] == "lenient")
        for r in results:
            r["speed_vs_lenient"] = r["tokens_a_forward"] / base if base else 0.0
            show(r.pop("rule"), r)
        return 0
    if len(argv) == 2 and argv[0] in ("pq", "widetwin"):
        with open(argv[1]) as f:
            lines = f.read().splitlines()
        show("lenient acceptance" if argv[0] == "pq" else "wide rounds", (lenient_report if argv[0] == "pq" else widetwin_report)(lines))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
