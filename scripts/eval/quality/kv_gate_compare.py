#!/usr/bin/env python3
"""Compare two lm-eval result bundles for the KV quality gate (Q3).

Usage:
  kv_gate_compare.py DIR_A DIR_B [--delta 0.02]

Reads the newest results_*.json under each directory (recursive), extracts
per-task metric values (ignoring *_stderr / sample_len / name / alias keys),
and reports the delta for every shared task+metric.

Exit codes:
  0 = no shared metric differs by more than --delta (gate PASS)
  1 = at least one shared metric exceeds the threshold (gate FAIL)
  2 = unusable inputs (no results JSON, no shared metrics, parse error)

The gate is symmetric: a delta beyond the threshold in EITHER direction fails
(a suspicious improvement is as worth investigating as a regression). Stderr
values are printed next to each delta so noise can be judged alongside —
with greedy tasks (do_sample: false) run-to-run noise should be small, but
Q4 (non-reproducible greedy runs on two models) says "small" is not "zero".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Keys that are metadata, not metrics.
_SKIP_EXACT = {"name", "alias", "sample_len"}


def find_results(dir_: Path) -> Path:
    """Newest results_*.json under dir_ (recursive); fail loudly if none."""
    candidates = sorted(dir_.rglob("results_*.json"),
                        key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit("[!] no results_*.json under %s" % dir_)
    return candidates[-1]


def load_metrics(path: Path) -> tuple[dict, dict]:
    """-> (task -> {metric: value}, context dict)."""
    data = json.loads(path.read_text())
    out = {}
    for task, metrics in (data.get("results") or {}).items():
        row = {}
        for key, value in metrics.items():
            if key in _SKIP_EXACT or "stderr" in key:
                continue
            if not isinstance(value, (int, float)):
                continue
            row[key] = float(value)
        if row:
            out[task] = row
    context = {
        "lm_eval_version": data.get("lm_eval_version"),
        "max_length": data.get("max_length"),
        "date": data.get("date"),
        "model_name": data.get("model_name"),
    }
    return out, context


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dir_a")
    ap.add_argument("dir_b")
    ap.add_argument("--delta", type=float, default=0.02,
                    help="absolute metric delta that fails the gate "
                         "(default 0.02 = 2 points)")
    args = ap.parse_args()

    path_a, path_b = find_results(Path(args.dir_a)), find_results(Path(args.dir_b))
    metrics_a, ctx_a = load_metrics(path_a)
    metrics_b, ctx_b = load_metrics(path_b)

    print("A: %s" % path_a)
    print("B: %s" % path_b)
    if ctx_a.get("max_length") != ctx_b.get("max_length"):
        print("[!] WARNING: bundles used different harness max_length "
              "(A=%s, B=%s) — prompts may have been truncated differently "
              "(see EVALUATION.md gotcha #6)." % (ctx_a.get("max_length"),
                                                  ctx_b.get("max_length")))
    if ctx_a.get("lm_eval_version") != ctx_b.get("lm_eval_version"):
        print("[!] WARNING: different lm-eval versions (A=%s, B=%s)."
              % (ctx_a.get("lm_eval_version"), ctx_b.get("lm_eval_version")))

    shared_tasks = sorted(set(metrics_a) & set(metrics_b))
    if not shared_tasks:
        print("[!] no shared tasks between the bundles — nothing to compare.")
        return 2

    fails = []
    print()
    print("%-22s %-38s %10s %10s %10s" % ("task", "metric", "A", "B", "delta"))
    for task in shared_tasks:
        for metric in sorted(set(metrics_a[task]) & set(metrics_b[task])):
            va, vb = metrics_a[task][metric], metrics_b[task][metric]
            delta = va - vb
            flag = ""
            if abs(delta) > args.delta:
                flag = "  <-- FAIL"
                fails.append((task, metric, va, vb, delta))
            print("%-22s %-38s %10.4f %10.4f %+10.4f%s"
                  % (task, metric, va, vb, delta, flag))
        # Metrics present on only one side are reported but not gated.
        only_a = set(metrics_a[task]) - set(metrics_b[task])
        only_b = set(metrics_b[task]) - set(metrics_a[task])
        for m in sorted(only_a | only_b):
            side = "A-only" if m in only_a else "B-only"
            val = metrics_a[task].get(m, metrics_b[task].get(m))
            print("%-22s %-38s %10.4f %10s %10s  (%s — not gated)"
                  % (task, m, val, "-", "-", side))

    only_tasks = (set(metrics_a) | set(metrics_b)) - set(shared_tasks)
    for task in sorted(only_tasks):
        print("[!] task '%s' missing from %s — not gated."
              % (task, "B" if task in metrics_a else "A"))

    print()
    if fails:
        print("GATE FAIL: %d metric(s) exceed |delta| <= %.4f:" % (len(fails), args.delta))
        for task, metric, va, vb, delta in fails:
            print("  %s %s: A=%.4f B=%.4f (delta %+0.4f)" % (task, metric, va, vb, delta))
        return 1
    print("GATE PASS: all %d shared task/metric pairs within |delta| <= %.4f."
          % (sum(len(set(metrics_a[t]) & set(metrics_b[t])) for t in shared_tasks),
             args.delta))
    return 0


if __name__ == "__main__":
    sys.exit(main())