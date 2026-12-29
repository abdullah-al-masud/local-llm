#!/usr/bin/env python3
# scripts/eval/speed/bench_summary.py
"""Combine every saved benchmark run under benchmarks/results/ into ONE
comparison table: prints a terminal summary and writes a CSV that opens
directly in Excel/LibreOffice. Optional --xlsx also writes a real Excel
workbook (needs openpyxl; CSV needs nothing).

This is the persistent companion to `bench_llm.py --report` (which only
prints). Run it any time to refresh the table from whatever result JSONs
exist; benchmark_all.sh calls it automatically after every batch run.

Rows are ordered by model size (largest first, parsed from the model name,
e.g. "35b"), then by fastest decode speed within the same size.

Python 3.8+, stdlib only (same convention as bench_llm.py).

Usage:
  python3 scripts/eval/speed/bench_summary.py                  # -> benchmarks/results/benchmark_summary.csv
  python3 scripts/eval/speed/bench_summary.py --out my.csv    # custom CSV path
  python3 scripts/eval/speed/bench_summary.py --xlsx          # + <csv-basename>.xlsx (openpyxl)
  python3 scripts/eval/speed/bench_summary.py OTHER_DIR       # results dir other than the default
  python3 scripts/eval/speed/bench_summary.py --presentation  # + <csv-basename>_presentation.csv
                                                   #   (README-friendly: business
                                                   #   column names, units, rounding)
"""
import argparse
import csv
from datetime import datetime
import glob
import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")


def nz(v):
    """None -> '' so CSV cells and the terminal table stay uniform."""
    return "" if v is None else v


def fmt_num(v, nd):
    """Round a numeric cell to nd decimals; '' for missing/unparseable."""
    try:
        return ("%." + str(nd) + "f") % float(v)
    except (TypeError, ValueError):
        return ""


def fmt_date(ts):
    """20261214_075919 -> '2026-12-14 07:59'; pass through anything else."""
    try:
        return datetime.strptime(str(ts), "%Y%m%d_%H%M%S").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(ts or "")


def cold_prefill(r):
    """Cold-prompt prefill tok/s: recorded value, or derived from TTFT for
    result files saved before prefill_tps_cold existed (same fallback as
    bench_llm.py --report)."""
    if not r:
        return None
    if r.get("prefill_tps_cold"):
        return r["prefill_tps_cold"]
    pt, tt = r.get("prompt_tokens"), r.get("ttft_s")
    if pt and tt:
        return round(pt / tt, 1)
    return None


# Model parameter size embedded in the model name, e.g. "35b" in
# "qwen4-35b-a3b", "1.5b" in "qwen2.5-coder-1.5b-instruct-q8_0". Quant
# suffixes like "q4_k_m" / "iq4_xs" never contain a digit directly
# followed by 'b', so they don't match. First hit wins, which handles
# MoE names like "35b-a3b" (total params, not the active subset).
MODEL_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)b", re.IGNORECASE)


def model_size_b(model):
    """Parameter count in billions parsed from the model name; 0.0 when the
    name carries no recognizable size (those rows sort last)."""
    m = MODEL_SIZE_RE.search(model or "")
    return float(m.group(1)) if m else 0.0


def best_decode_tps(d):
    """Highest decode_tps recorded across the run's workloads (0.0 when no
    numeric speed exists) — used as the within-size ranking key."""
    vals = [float(r["decode_tps"]) for r in d.get("results", [])
            if r.get("decode_tps") is not None]
    return max(vals) if vals else 0.0


def load_runs(results_dir):
    """Every readable bench_*.json under results_dir, oldest first (filenames
    start with the run timestamp, so name order == time order)."""
    paths = sorted(glob.glob(os.path.join(results_dir, "bench_*.json")))
    runs = []
    for p in paths:
        try:
            with open(p) as f:
                d = json.load(f)
        except Exception as exc:
            print("[summary] skipping %s: %s" % (os.path.basename(p), exc),
                  file=sys.stderr)
            continue
        d["_file"] = os.path.basename(p)
        runs.append(d)
    return runs


def build_table(runs):
    """Pivot runs into (header, rows). One row per run; metadata columns plus
    4 metric columns per workload (decode_tps, ttft_s, cold prefill tps, VRAM
    after). needle/hash columns are added only when some run recorded them."""
    workloads = []
    for d in runs:
        for r in d.get("results", []):
            n = r.get("name")
            if n and n not in workloads:
                workloads.append(n)
    has_needle = any("needle_found" in r
                     for d in runs for r in d.get("results", []))
    has_hash = any("hash_crosscheck" in r
                   for d in runs for r in d.get("results", []))

    header = ["tag", "model", "timestamp", "n_ctx", "build", "file"]
    decode_idx = {}
    for w in workloads:
        decode_idx[w] = len(header)
        header += ["%s.decode_tps" % w, "%s.ttft_s" % w,
                   "%s.prefill_cold_tps" % w, "%s.vram_mib" % w]
        if has_needle:
            header.append("%s.needle_ok" % w)
        if has_hash:
            header.append("%s.hash_check" % w)

    rows = []
    for d in runs:
        srv = d.get("server") or {}
        by = {r.get("name"): r for r in d.get("results", [])}
        row = [nz(d.get("tag", "?")), nz(d.get("model", "?")),
               nz(d.get("timestamp", "")), nz(srv.get("n_ctx", "")),
               nz(srv.get("build", "")), d["_file"]]
        for w in workloads:
            r = by.get(w)
            row += [nz(r.get("decode_tps")) if r else "",
                    nz(r.get("ttft_s")) if r else "",
                    nz(cold_prefill(r)) if r else "",
                    nz(r.get("vram_used_mib_after")) if r else ""]
            if has_needle:
                v = r.get("needle_found") if r else None
                row.append("" if v is None else ("yes" if v else "NO"))
            if has_hash:
                row.append(nz(r.get("hash_crosscheck")) if r else "")
        rows.append(row)
    return header, rows, workloads, decode_idx


# Presentation-table config: workload -> (display label, metrics to show).
# Unknown workloads fall back to (name, decode + first token). Metric keys:
#   decode       -> decode_tps, 1 decimal
#   first_token  -> ttft_s, 2 decimals
#   cold_prefill -> prefill_tps_cold (or derived), 1 decimal
#   needle       -> needle_found as yes/no
PRESENTATION_WORKLOADS = {
    "short_greedy": ("Short Q&A", ("decode", "first_token")),
    "code_greedy": ("Code gen", ("decode", "first_token")),
    "prefill_med": ("Long prompt (~2-3k tok)", ("cold_prefill",)),
    "long_needle": ("Long needle (~120k tok)", ("cold_prefill", "needle")),
}

PRESENTATION_METRIC_HEADERS = {
    "decode": "%s - decode (tok/s)",
    "first_token": "%s - first token (s)",
    "cold_prefill": "%s - cold prefill (tok/s)",
    "needle": "%s - needle recall",
}


def build_presentation_table(runs):
    """README-friendly pivot of the same data as build_table(): one row per
    run, business column names with explicit units, rounded values, and a
    single Peak VRAM column (max across workloads, GiB) and a Hash-stable
    column (greedy double-pass reproducibility across workloads: yes if every
    recorded hash_crosscheck is MATCH, no if any is DIFF, — if none recorded).
    The raw CSV keeps the full per-workload detail; this is the table meant
    for sharing."""
    workloads = []
    for d in runs:
        for r in d.get("results", []):
            n = r.get("name")
            if n and n not in workloads:
                workloads.append(n)

    header = ["Run", "Model", "Date", "Context (tokens)"]
    for w in workloads:
        label, metrics = PRESENTATION_WORKLOADS.get(w, (w, ("decode", "first_token")))
        for m in metrics:
            header.append(PRESENTATION_METRIC_HEADERS[m] % label)
    header.append("Peak VRAM (GiB)")
    header.append("Hash-stable")

    rows = []
    for d in runs:
        srv = d.get("server") or {}
        by = {r.get("name"): r for r in d.get("results", [])}
        row = [nz(d.get("tag", "?")), nz(d.get("model", "?")),
               fmt_date(d.get("timestamp")), nz(srv.get("n_ctx", ""))]
        vrams = []
        for w in workloads:
            r = by.get(w)
            label, metrics = PRESENTATION_WORKLOADS.get(w, (w, ("decode", "first_token")))
            for m in metrics:
                if not r:
                    row.append("")
                    continue
                if m == "decode":
                    row.append(fmt_num(r.get("decode_tps"), 1))
                elif m == "first_token":
                    row.append(fmt_num(r.get("ttft_s"), 2))
                elif m == "cold_prefill":
                    row.append(fmt_num(cold_prefill(r), 1))
                elif m == "needle":
                    v = r.get("needle_found")
                    row.append("" if v is None else ("yes" if v else "no"))
            if r:
                v = r.get("vram_used_mib_after")
                if v is not None:
                    vrams.append(float(v))
        row.append("%.1f" % (max(vrams) / 1024.0) if vrams else "")
        hashes = [r.get("hash_crosscheck") for r in by.values()
                  if r.get("hash_crosscheck")]
        if not hashes:
            row.append("—")
        elif any(h != "MATCH" for h in hashes):
            row.append("no")
        else:
            row.append("yes")
        rows.append(row)
    return header, rows


def print_terminal_table(rows, workloads, decode_idx):
    """Headline table: decode tok/s per run per workload (the full metric set
    lives in the CSV)."""
    print()
    print("== decode tok/s per run ==")
    hdr = "%-36s" % "run" + "".join("%13s" % w for w in workloads)
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        label = ("%s / %s" % (row[0], row[1]))[:36]
        line = "%-36s" % label
        for w in workloads:
            v = row[decode_idx[w]]
            line += "%13s" % (("%.1f" % float(v)) if v != "" else "-")
        print(line)


def write_csv(path, header, rows):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_xlsx(path, header, rows):
    """Excel workbook via openpyxl (optional dependency). Returns True on
    success, False (with a hint) when openpyxl is not installed."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("[summary] --xlsx requested but openpyxl is not installed; "
              "CSV was written. Enable Excel output with: pip install openpyxl",
              file=sys.stderr)
        return False
    wb = Workbook()
    ws = wb.active
    ws.title = "summary"
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in rows:
        ws.append(row)
    ws.freeze_panes = "A2"
    for i, name in enumerate(header, 1):
        width = max([len(str(name))] + [len(str(r[i - 1])) for r in rows])
        ws.column_dimensions[get_column_letter(i)].width = min(width + 2, 40)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    wb.save(path)
    return True


def main():
    ap = argparse.ArgumentParser(
        description="combine all saved benchmark runs into one summary table")
    ap.add_argument("results_dir", nargs="?", default=DEFAULT_RESULTS_DIR,
                    help="directory with bench_*.json (default: %(default)s)")
    ap.add_argument("--out", default=None,
                    help="CSV output path (default: <results_dir>/"
                         "benchmark_summary.csv)")
    ap.add_argument("--xlsx", action="store_true",
                    help="also write an .xlsx next to the CSV (needs openpyxl)")
    ap.add_argument("--presentation", action="store_true",
                    help="also write a README-friendly CSV next to it "
                         "(<csv-basename>_presentation.csv) with business "
                         "column names, explicit units and rounded values")
    args = ap.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        print("[summary] no bench_*.json files under %s" % args.results_dir,
              file=sys.stderr)
        return 1

    # Sort: largest model first; within the same size, fastest decode first.
    # Stable sort keeps equal-key runs in chronological (filename) order.
    runs.sort(key=lambda d: (-model_size_b(d.get("model", "")),
                             -best_decode_tps(d),
                             d.get("_file", "")))

    header, rows, workloads, decode_idx = build_table(runs)
    print("[summary] %d run(s), workloads: %s"
          % (len(runs), ", ".join(workloads)))
    print_terminal_table(rows, workloads, decode_idx)

    csv_path = args.out or os.path.join(args.results_dir,
                                        "benchmark_summary.csv")
    write_csv(csv_path, header, rows)
    print()
    print("[summary] full table (%d columns, all metrics per workload) -> %s"
          % (len(header), csv_path))
    if args.xlsx:
        xlsx_path = os.path.splitext(csv_path)[0] + ".xlsx"
        if write_xlsx(xlsx_path, header, rows):
            print("[summary] Excel workbook -> %s" % xlsx_path)
    if args.presentation:
        pres_path = os.path.splitext(csv_path)[0] + "_presentation.csv"
        pheader, prows = build_presentation_table(runs)
        write_csv(pres_path, pheader, prows)
        print("[summary] presentation table (%d columns, business names) -> %s"
              % (len(pheader), pres_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())