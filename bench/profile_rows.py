"""Where a decode forward's time goes by its number of rows, from an PERMALLOY_PROFILE server log.

    python3 -I bench/profile_rows.py <profile log> [<timing log>] [--request N] [--rows LO-HI]

PERMALLOY_PROFILE (bench build) prints, after each request, a table per program: `forwards (rows M): K, T ms of GPU
each` and then one line per kernel or weight: `<name> <calls> calls <ms> ms <share>%`. This tool joins the decode
tables (`rows 1` to `rows 8`) of every request, or of request N, weighting each by its forwards, and prints a table
of milliseconds per forward for each name at each row count, with the added cost of a row from the fewest to the
most rows measured (or from LO to HI rows with --rows).

The profile runs each dispatch in a command buffer of its own, which makes a forward 1.3 to 3 times as long as
without it. With a timing log (PERMALLOY_TIMING, the same build, without PERMALLOY_PROFILE) the tool takes the real GPU
time of a forward of M rows from its `timing decode rows M` lines and scales that table's milliseconds by real /
profile total, so each name keeps its profile share. That assumes the profile slows every kernel alike, which holds
only roughly (kernels of every kind slowed by 1.1 to 1.9 times between two starts in the same log). Without a
timing log it prints the profile's own milliseconds.
"""

import re
import sys

TABLE = re.compile(r"forwards \(rows (\d+)\): (\d+), ([0-9.]+) ms of GPU each")
ROW = re.compile(r"\s+(\S+)\s+([0-9.]+) calls\s+([0-9.]+) ms")
REQUEST = re.compile(r"request (\d+):")
TIMING = re.compile(r"timing decode rows (\d+): (\d+) forwards, ms each: gpu ([0-9.]+)")


def profile_tables(lines, request=None):
    """{rows: {"forwards": n, "ms": total ms of a forward, "names": {name: (calls, ms)}}}, weighted means over the
    decode tables of every request (or of `request`)."""
    sums = {}
    current = None
    req = None
    for line in lines:
        m = REQUEST.match(line)
        if m:
            req = int(m.group(1))
            current = None
            continue
        m = TABLE.match(line)
        if m:
            current = None
            if request is None or req == request:
                rows, n, ms = int(m.group(1)), int(m.group(2)), float(m.group(3))
                t = sums.setdefault(rows, {"forwards": 0, "ms": 0.0, "names": {}})
                t["forwards"] += n
                t["ms"] += n * ms
                current = (t, n)
            continue
        if line.startswith("forwards ("):
            current = None
            continue
        m = ROW.match(line)
        if m and current:
            t, n = current
            calls, ms = t["names"].get(m.group(1), (0.0, 0.0))
            t["names"][m.group(1)] = (calls + n * float(m.group(2)), ms + n * float(m.group(3)))
    out = {}
    for rows, t in sums.items():
        n = t["forwards"]
        out[rows] = {"forwards": n, "ms": t["ms"] / n, "names": {k: (c / n, ms / n) for k, (c, ms) in t["names"].items()}}
    return out


def real_times(lines):
    """{rows: GPU ms of a forward} from `timing decode rows M` lines, weighted by their forwards."""
    sums = {}
    for line in lines:
        m = TIMING.match(line)
        if m:
            rows, n, gpu = int(m.group(1)), int(m.group(2)), float(m.group(3))
            s = sums.setdefault(rows, [0, 0.0])
            s[0] += n
            s[1] += n * gpu
    return {rows: s[1] / s[0] for rows, s in sums.items() if s[0]}


def scaled(tables, real):
    """The tables with each name's ms times real / profile total of its table, so a table sums to the real GPU time
    of its forward; a table with no real time stays as it is. Also returns the factor, by rows."""
    out, factors = {}, {}
    for rows, t in tables.items():
        if rows not in real or t["ms"] <= 0:
            out[rows] = t
            continue
        k = real[rows] / t["ms"]
        factors[rows] = k
        out[rows] = {"forwards": t["forwards"], "ms": real[rows], "names": {n: (c, ms * k) for n, (c, ms) in t["names"].items()}}
    return out, factors


def table(tables):
    """Rows of (name, [ms at each row count], added ms a row), sorted by the added ms, largest first; the row
    counts used."""
    counts = sorted(tables)
    names = set()
    for t in tables.values():
        names |= set(t["names"])
    lo, hi = counts[0], counts[-1]
    rows = []
    for name in names:
        ms = [tables[r]["names"].get(name, (0.0, 0.0))[1] for r in counts]
        added = (ms[-1] - ms[0]) / (hi - lo) if hi > lo else 0.0
        rows.append((name, ms, added))
    rows.sort(key=lambda r: -r[2])
    return rows, counts


def main(argv):
    args = list(argv)
    request = None
    if "--request" in args:
        i = args.index("--request")
        request = int(args[i + 1])
        del args[i : i + 2]
    span = None
    if "--rows" in args:
        i = args.index("--rows")
        lo, _, hi = args[i + 1].partition("-")
        span = (int(lo), int(hi or lo))
        del args[i : i + 2]
    if not 1 <= len(args) <= 2:
        print(__doc__, file=sys.stderr)
        return 2
    with open(args[0]) as f:
        tables = profile_tables(f.read().splitlines(), request)
    if span:
        tables = {r: t for r, t in tables.items() if span[0] <= r <= span[1]}
    if not tables:
        print("no decode tables (forwards (rows M)) in the profile log", file=sys.stderr)
        return 1
    if len(args) == 2:
        with open(args[1]) as f:
            tables, factors = scaled(tables, real_times(f.read().splitlines()))
        for rows in sorted(factors):
            print(f"rows {rows}: profile times scaled by {factors[rows]:.3f} to the real GPU time")
    rows, counts = table(tables)
    lo, hi = counts[0], counts[-1]
    total_added = (tables[hi]["ms"] - tables[lo]["ms"]) / (hi - lo) if hi > lo else 0.0
    print(f"{'name':32}" + "".join(f"{'m=' + str(r):>9}" for r in counts) + f"{'ms/row':>9}{'share':>8}")
    print(f"{'forward':32}" + "".join(f"{tables[r]['ms']:9.3f}" for r in counts) + f"{total_added:9.3f}{'':>8}")
    print(f"{'(forwards)':32}" + "".join(f"{tables[r]['forwards']:9d}" for r in counts))
    for name, ms, added in rows:
        share = added / total_added * 100 if total_added else 0.0
        print(f"{name:32}" + "".join(f"{x:9.3f}" for x in ms) + f"{added:9.3f}{share:7.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
