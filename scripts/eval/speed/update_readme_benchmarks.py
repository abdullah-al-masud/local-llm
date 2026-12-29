#!/usr/bin/env python3
# scripts/eval/speed/update_readme_benchmarks.py
"""Sync the presentation benchmark CSV into README.md as a Markdown table.

Reads the README-friendly CSV written by `bench_summary.py --presentation`
(default: benchmarks/results/benchmark_summary_presentation.csv), renders it
as a GitHub-flavoured Markdown table, and replaces the block between the
markers `<!-- benchmark-table:start -->` and `<!-- benchmark-table:end -->`
in the README. The block is fully auto-generated (heading, table, and the
source note); everything between the markers is overwritten on every run, so
hand edits there are lost — edit the CSV pipeline instead.

Idempotent: if the README already matches, nothing is written.

Python 3.8+, stdlib only (same convention as bench_llm.py / bench_summary.py).

Usage:
  python3 scripts/eval/speed/update_readme_benchmarks.py            # sync README.md
  python3 scripts/eval/speed/update_readme_benchmarks.py --check    # dry run; exit 1 if
                                                         # the README would change
  python3 scripts/eval/speed/update_readme_benchmarks.py my.csv --readme docs/x.md
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_CSV = os.path.join(REPO_ROOT, "benchmarks", "results",
                           "benchmark_summary_presentation.csv")
DEFAULT_README = os.path.join(REPO_ROOT, "README.md")

START_MARKER = "<!-- benchmark-table:start -->"
END_MARKER = "<!-- benchmark-table:end -->"


def md_escape(cell):
    """Escape pipes and collapse newlines so a cell can't break the table."""
    return str(cell).replace("|", "\\|").replace("\n", " ").strip()


def build_block(header, rows):
    """Render the auto-generated README block (markers inclusive)."""
    lines = [START_MARKER,
             "",
             "### Benchmark runs (auto-generated)",
             "",
             "| " + " | ".join(md_escape(c) for c in header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(md_escape(c) for c in row) + " |")
    lines += [
        "",
        "> Generated from `benchmarks/results/"
        "benchmark_summary_presentation.csv` by "
        "`scripts/eval/speed/update_readme_benchmarks.py` — do not edit between the "
        "markers; refresh with "
        "`python3 scripts/bench_summary.py --presentation && "
        "python3 scripts/eval/speed/update_readme_benchmarks.py`.",
        "",
        END_MARKER,
    ]
    return "\n".join(lines)


def read_csv(path):
    with open(path, newline="") as f:
        table = list(csv.reader(f))
    if not table:
        raise SystemExit("[readme] %s is empty" % path)
    return table[0], table[1:]


def splice(text, block):
    """Replace the marked block (markers inclusive) with `block`."""
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise SystemExit(
            "[readme] markers not found — add this pair once, anywhere the "
            "table should live (everything between them is auto-generated):\n"
            "  %s\n  %s" % (START_MARKER, END_MARKER))
    return text[:start] + block + text[end + len(END_MARKER):]


def main():
    ap = argparse.ArgumentParser(
        description="sync the presentation benchmark CSV into the README "
                    "as a Markdown table between auto-generated markers")
    ap.add_argument("csv", nargs="?", default=DEFAULT_CSV,
                    help="presentation CSV to embed (default: %(default)s)")
    ap.add_argument("--readme", default=DEFAULT_README,
                    help="README to update (default: %(default)s)")
    ap.add_argument("--check", action="store_true",
                    help="dry run: exit 1 if the README would change, "
                         "write nothing")
    args = ap.parse_args()

    header, rows = read_csv(args.csv)
    with open(args.readme) as f:
        text = f.read()
    block = build_block(header, rows)
    new_text = splice(text, block)

    if new_text == text:
        print("[readme] %s already up to date" % args.readme)
        return 0
    if args.check:
        print("[readme] %s would change (%d row(s) in %s)"
              % (args.readme, len(rows), os.path.basename(args.csv)))
        return 1
    with open(args.readme, "w") as f:
        f.write(new_text)
    print("[readme] updated %s with %d row(s) from %s"
          % (args.readme, len(rows), args.csv))
    return 0


if __name__ == "__main__":
    sys.exit(main())