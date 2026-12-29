#!/usr/bin/env python3
# scripts/eval/quality/update_readme_quality.py
"""Sync quality-eval results into README.md as a Markdown table.

Scans the saved result bundles:
  - benchmarks/results/eval/<model-tag>/<run>/[<model>/]results_*.json
    (lm-evaluation-harness output via scripts/eval/quality/eval_quality.sh)
  - benchmarks/results/livecodebench/<model-tag>/<run>/Scenario.*_eval.json
    (LiveCodeBench via scripts/eval/quality/eval_livecodebench.sh)

Keeps the LATEST run per (model, benchmark), picks each benchmark's primary
metric (pass@1 > exact_match > acc > weighted_avg > f1 > first numeric),
renders a pivot table (rows = models, columns = benchmarks, cells = score in
%, higher is better), and replaces the block between the markers
`<!-- quality-table:start -->` and `<!-- quality-table:end -->` in the README.
Everything between the markers is auto-generated — hand edits there are lost.

Idempotent: if the README already matches, nothing is written.

Python 3.8+, stdlib only (same convention as update_readme_benchmarks.py).

Usage:
  python3 scripts/eval/quality/update_readme_quality.py            # sync README.md
  python3 scripts/eval/quality/update_readme_quality.py --check    # dry run;
                                                                   # exit 1 if
                                                                   # README changes
  python3 scripts/eval/quality/update_readme_quality.py --readme docs/x.md
"""
import argparse
import glob
import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
RESULTS_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")
DEFAULT_README = os.path.join(REPO_ROOT, "README.md")

START_MARKER = "<!-- quality-table:start -->"
END_MARKER = "<!-- quality-table:end -->"

# Pivot column order; unknown benchmarks sort alphabetically after these.
TASK_ORDER = ["humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "gsm8k",
              "gsm8k_platinum", "aime25", "mmlu_pro", "ifeval",
              "mmlu_flan_n_shot_generative", "codegeneration"]
# lm-eval emits per-subject subtasks (mmlu_pro_biology, ...) alongside the
# aggregate 'mmlu_pro' result — they would blow the pivot up to ~25 columns.
SUBTASK_PREFIXES = ("mmlu_pro_",)
# lm-eval metric keys look like "exact_match,none"; prefer these in order.
METRIC_PRIORITY = ["pass@1", "exact_match", "acc", "weighted_avg", "f1",
                   "bleu", "perfection"]


def md_escape(cell):
    """Escape pipes and collapse newlines so a cell can't break the table."""
    return str(cell).replace("|", "\\|").replace("\n", " ").strip()


def pick_metric(metrics):
    """Primary (metric_key, value) from one lm-eval task result dict."""
    items = [(k, v) for k, v in metrics.items()
             if isinstance(v, (int, float)) and not isinstance(v, bool)
             and "_stderr" not in k and k != "sample_len"]
    if not items:
        return None
    for pref in METRIC_PRIORITY:
        for k, v in items:
            if k.startswith(pref):
                return k, float(v)
    k, v = items[0]
    return k, float(v)


def run_date(run_dir):
    """'20261223T014841_custom-...' -> '2026-12-23' (or '' if unparseable)."""
    m = re.match(r"(\d{4})(\d{2})(\d{2})T\d{6}", run_dir or "")
    return "%s-%s-%s" % m.groups() if m else ""


def scan():
    """latest[(model_tag, benchmark)] = (score_pct, date_str, metric_key)."""
    latest = {}
    # --- lm-eval: eval/<tag>/<run>/[<model>/]results_*.json ---
    pattern = os.path.join(RESULTS_DIR, "eval", "**", "results_*.json")
    for path in sorted(glob.glob(pattern, recursive=True)):
        rel = os.path.relpath(path, RESULTS_DIR).replace(os.sep, " ").split()
        # eval <tag> <run> [<model>] results_*.json
        if len(rel) < 4 or rel[0] != "eval":
            continue
        tag, run = rel[1], rel[2]
        try:
            with open(path) as f:
                d = json.load(f)
        except (ValueError, OSError):
            continue
        results = d.get("results")
        if not isinstance(results, dict):
            continue
        date = run_date(run)
        for task, metrics in results.items():
            if not isinstance(metrics, dict):
                continue
            if task.startswith(SUBTASK_PREFIXES):
                continue
            picked = pick_metric(metrics)
            if not picked:
                continue
            key, value = picked
            prev = latest.get((tag, task))
            if prev is None or date >= prev[1]:
                latest[(tag, task)] = (value * 100.0, date, key)
    # --- LiveCodeBench: livecodebench/<tag>/<run>/Scenario.*_eval.json ---
    pattern = os.path.join(RESULTS_DIR, "livecodebench", "*", "*",
                           "Scenario.*_eval.json")
    for path in sorted(glob.glob(pattern)):
        rel = os.path.relpath(path, RESULTS_DIR).replace(os.sep, " ").split()
        if len(rel) < 4 or rel[0] != "livecodebench":
            continue
        tag, run = rel[1], rel[2]
        try:
            with open(path) as f:
                d = json.load(f)
        except (ValueError, OSError):
            continue
        if not (isinstance(d, list) and d and isinstance(d[0], dict)):
            continue
        acc = d[0].get("pass@1")
        if not isinstance(acc, (int, float)):
            continue
        date = run_date(run)
        prev = latest.get((tag, "codegeneration"))
        if prev is None or date >= prev[1]:
            latest[(tag, "codegeneration")] = (float(acc) * 100.0, date, "pass@1")
    return latest


def build_block(latest):
    """Render the auto-generated README block (markers inclusive)."""
    models = sorted({m for m, _ in latest})
    benchmarks = sorted({b for _, b in latest},
                        key=lambda b: (TASK_ORDER.index(b)
                                       if b in TASK_ORDER else len(TASK_ORDER), b))
    header = ["Model"] + benchmarks + ["Latest run"]
    lines = [START_MARKER,
             "",
             "### Quality evaluation results (auto-generated)",
             "",
             "Scores are the primary metric per benchmark in % (higher is "
             "better); the latest saved run per model+benchmark wins.",
             "",
             "| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for model in models:
        cells, latest_date = [], ""
        for b in benchmarks:
            entry = latest.get((model, b))
            if entry:
                cells.append("%.1f" % entry[0])
                latest_date = max(latest_date, entry[1])
            else:
                cells.append("–")
        lines.append("| " + " | ".join(
            [md_escape(model)] + cells + [latest_date or "–"]) + " |")
    lines += [
        "",
        "> Generated from `benchmarks/results/` by "
        "`scripts/eval/quality/update_readme_quality.py` — do not edit between "
        "the markers; refresh after any eval run (the eval dashboard's Results "
        "tab has a sync button).",
        "",
        END_MARKER,
    ]
    return "\n".join(lines)


def splice(text, block):
    """Replace the marked block (markers inclusive) with `block`."""
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise SystemExit(
            "[readme-quality] markers not found — add this pair once, anywhere "
            "the table should live (everything between them is auto-generated):\n"
            "  %s\n  %s" % (START_MARKER, END_MARKER))
    return text[:start] + block + text[end + len(END_MARKER):]


def main():
    ap = argparse.ArgumentParser(
        description="sync saved quality-eval results into the README as a "
                    "Markdown pivot table between auto-generated markers")
    ap.add_argument("--readme", default=DEFAULT_README,
                    help="README to update (default: %(default)s)")
    ap.add_argument("--check", action="store_true",
                    help="dry run: exit 1 if the README would change, "
                         "write nothing")
    args = ap.parse_args()

    latest = scan()
    with open(args.readme) as f:
        text = f.read()
    block = build_block(latest)
    new_text = splice(text, block)

    if new_text == text:
        print("[readme-quality] %s already up to date" % args.readme)
        return 0
    if args.check:
        print("[readme-quality] %s would change (%d model+benchmark score(s))"
              % (args.readme, len(latest)))
        return 1
    with open(args.readme, "w") as f:
        f.write(new_text)
    print("[readme-quality] updated %s with %d score(s) from %d run(s)"
          % (args.readme, len(latest),
             len({(m, r) for (m, b), (v, r, k) in latest.items()})))
    return 0


if __name__ == "__main__":
    sys.exit(main())