"""Holds the documents to the code: options, PERMALLOY_* variables, the fast profile's values, links, file names and tables.
Needs neither a model nor a build.

    python3 -I -B tests/test_docs.py
"""

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", ROOT / "bench/README.md", *sorted((ROOT / "docs").glob("*.md"))]
# Named by the unit tests alone.
NOT_SETTINGS = {"PERMALLOY_A", "PERMALLOY_B", "PERMALLOY_AB_NOT_SET", "PERMALLOY_SETTING_TEST"}
# Made by the build; part of a benchmark's made-up project.
NOT_HERE = {"src/kernel_sums.txt", "tools/report.py"}


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def prose(text):
    """The page without its code blocks."""
    return re.sub(r"^ *```.*?^ *```", "", text, flags=re.S | re.M)


def cells(line):
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def tables(text):
    """The tables of a page, each a list of rows of cells."""
    found, rows = [], []
    for line in [*prose(text).split("\n"), ""]:
        if line.lstrip().startswith("|"):
            rows.append(cells(line))
        elif rows:
            found.append(rows)
            rows = []
    return found


def anchors(text):
    """GitHub's anchor of each heading."""
    heads = re.findall(r"^#+ (.+)$", prose(text), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", re.sub(r"\[(.*?)\]\(.*?\)", r"\1", h).lower()).replace(" ", "-") for h in heads}


def described():
    """The variables that have a row in TUNING.md: name -> the table's head and the row."""
    out = {}
    for table in tables(read("docs/TUNING.md")):
        for row in table[2:]:
            for name in re.findall(r"`(PERMALLOY_\w+)`", row[0]):
                out[name] = dict(zip(table[0], row))
    return out


class Docs(unittest.TestCase):
    def test_every_variable_is_described_and_exists(self):
        used = {n for f in (ROOT / "src").glob("*.zig") for n in re.findall(r'"(PERMALLOY_\w+)"', f.read_text(encoding="utf-8"))}
        self.assertEqual(used - NOT_SETTINGS, set(described()))

    def test_the_variables_of_every_build(self):
        used = {n for f in (ROOT / "src").glob("*.zig") for n in re.findall(r'\bos\.setting\("(PERMALLOY_\w+)"', f.read_text(encoding="utf-8"))}
        section = read("docs/TUNING.md").split("## Read by every build")[1].split("\n## ")[0]
        self.assertEqual(used - NOT_SETTINGS, {row[0].strip("`") for row in tables(section)[0][2:]})

    def test_every_option_is_described_and_exists(self):
        taken = set(re.findall(r'"(--[a-z-]+)"', read("src/main.zig"))) - {"--help"}
        table = next(t for t in tables(read("README.md")) if t[0][0] == "Option")
        self.assertEqual(taken, {re.match(r"`(--[\w-]+)", row[0]).group(1) for row in table[2:]})

    def test_the_fast_profiles_values(self):
        body = read("src/model.zig").split("pub const speed_profile = struct {")[1].split("\n};")[0]
        code = dict(re.findall(r"pub const (\w+)(?:: \w+)? = (.+);", body))
        names = {
            "tile": "TILE", "tile_min": "TILE_MIN", "mx": "MX", "rows": "ROWS", "chain": "CHAIN", "least": "LEAST", "gpu_chain": "GPU_CHAIN",
            "screen": "SCREEN", "head_keep": "HEAD_SCREEN", "repeat_run": "LENIENT_REPEAT", "copy_rows": "COPY", "copy_window": "COPY_WINDOW",
            "draft_below": "DRAFT_SHORT", "draft_seen": "DRAFT_SEEN", "seen_far": "SEEN_FAR", "wide": "WIDE", "bank_one": "BANK_ONE",
        }
        rows = described()
        for const, name in names.items():
            want = code[const].strip('"')
            if "<<" in want:
                want = str(int(want.split("<<")[0]) << int(want.split("<<")[1]))
            said = rows["PERMALLOY_" + name]["`fast`"].strip("`")
            self.assertEqual({"on": "true", "1": "true"}.get(said, said) if want == "true" else said, want, name)

    def test_links_lead_somewhere(self):
        for page in PAGES:
            for link in re.findall(r"\]\(([^)\s]+)\)", prose(page.read_text(encoding="utf-8"))):
                if link.startswith("http"):
                    continue
                path, _, anchor = link.partition("#")
                target = (page.parent / path).resolve() if path else page
                self.assertTrue(target.exists(), f"{page.name}: {link}")
                if anchor:
                    self.assertIn(anchor, anchors(target.read_text(encoding="utf-8")), f"{page.name}: {link}")

    def test_files_named_are_there(self):
        for page in [*PAGES, ROOT / "NOTICE"]:
            for name in re.findall(r"`((?:src|kernels|tests|tools|bench|sandbox|docs)/[\w./*-]+)", page.read_text(encoding="utf-8")):
                if name not in NOT_HERE:
                    self.assertTrue(list(ROOT.glob(name.rstrip("/"))), f"{page.name}: {name}")

    def test_tables_keep_their_columns(self):
        for page in PAGES:
            for table in tables(page.read_text(encoding="utf-8")):
                for row in table:
                    self.assertEqual(len(row), len(table[0]), f"{page.name}: {row[0]}")


if __name__ == "__main__":
    unittest.main()
