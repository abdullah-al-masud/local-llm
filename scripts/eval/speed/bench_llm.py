#!/usr/bin/env python3
# scripts/eval/speed/bench_llm.py
"""Measurement & accuracy guardrail harness for llama-server (Task 1).

Measures decode tok/s, TTFT, prefill tok/s, VRAM, and greedy output hashes
for a fixed workload suite, so every optimization can be A/B validated
without noise (see RESEARCH_INFERENCE_SPEEDUPS.md, thc1006 audit lessons).

Python 3.8+, stdlib only.

Usage:
  python3 scripts/eval/speed/bench_llm.py --tag baseline            # run suite, save JSON
  python3 scripts/eval/speed/bench_llm.py --tag mtp --long          # include long-ctx suite
  python3 scripts/eval/speed/bench_llm.py --compare a.json b.json   # diff two runs
  python3 scripts/eval/speed/bench_llm.py --report [DIR]            # cross-run/model tables

Metric notes (cross-checked against upstream llama.cpp server-common.cpp and
tools/server/bench/speed-bench/speed_bench.py):
  - decode_tps is the server's own `timings.predicted_per_second` (same counter
    family llama-bench / speed_bench.py report) from the non-stream pass.
  - prefill_tps is the server's `timings.prompt_per_second`, which llama.cpp
    computes over the *uncached remainder only* — on a warm prompt cache this
    is not cold-prefill speed. prefill_tps_cold (prompt_tokens / TTFT from the
    streaming pass, which always runs first on a cold prompt) is the honest
    cold-prompt prefill number. For clean A/B TTFT/prefill comparisons, restart
    the server between runs (the prompt cache survives across runs otherwise).
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")


def http_post_json(url, payload, timeout=900):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def vram_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"], text=True)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def server_props(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/props", timeout=10) as r:
            props = json.loads(r.read().decode())
        gen = props.get("default_generation_settings", {})
        return {
            "n_ctx": gen.get("n_ctx"),
            "model_path": props.get("model_path", "?"),
            "build": props.get("build_info", "?"),
        }
    except Exception as exc:
        return {"error": str(exc)}


def stream_chat(url, model, messages, max_tokens, temperature=0.0, seed=42):
    """One streamed greedy chat request. Returns timing + text + hashes."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.time()
    t_first_content = None
    t_last_content = None
    chunks = []
    usage = {}
    with http_post_json(url.rstrip("/") + "/v1/chat/completions", payload) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            # Qwen4 thinking mode emits into reasoning_content; capture both
            # in arrival order so the hash covers the full generation.
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                now = time.time()
                if t_first_content is None:
                    t_first_content = now
                t_last_content = now
                chunks.append(piece)
    t_end = time.time()
    text = "".join(chunks)
    completion_tokens = usage.get("completion_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    # Fallbacks if the server omits usage: chunk count / char estimate.
    if completion_tokens is None:
        completion_tokens = len(chunks)
    if prompt_tokens is None:
        prompt_tokens = max(1, sum(len(m.get("content", "")) for m in messages) // 4)
    ttft_s = (t_first_content - t0) if t_first_content else (t_end - t0)
    decode_s = 0.0
    if t_first_content and t_last_content and t_last_content > t_first_content:
        decode_s = t_last_content - t_first_content
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 3),
        "decode_s": round(decode_s, 3),
        "wall_s": round(t_end - t0, 3),
        "prefill_tps": round(prompt_tokens / ttft_s, 1) if ttft_s > 0 else None,
        "decode_tps": round((completion_tokens - 1) / decode_s, 1) if decode_s > 0 else None,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text_head": text[:120],
    }


def batch_chat(url, model, messages, max_tokens, temperature=0.0, seed=42):
    """Non-stream request: server-side `timings` are authoritative for decode
    and prefill speed (client-side SSE chunk timing is distorted by buffering).
    Also returns the full text for hashing / needle checks."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }
    with http_post_json(url.rstrip("/") + "/v1/chat/completions", payload) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    choice = (obj.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    timings = obj.get("timings") or {}
    usage = obj.get("usage") or {}
    ptd = usage.get("prompt_tokens_details") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n")),
        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n")),
        "cached_tokens": ptd.get("cached_tokens", timings.get("cache_n")),
        "finish_reason": choice.get("finish_reason"),
        "decode_tps": round(timings["predicted_per_second"], 1) if timings.get("predicted_per_second") else None,
        "prefill_tps": round(timings["prompt_per_second"], 1) if timings.get("prompt_per_second") else None,
        "prompt_ms": timings.get("prompt_ms"),
        "decode_ms": timings.get("predicted_ms"),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text": text[:8000],
        "text_head": text[:120],
    }


def make_filler_paragraphs(n):
    base = ("The transformer architecture processes tokens through stacked attention "
            "and feed-forward layers. KV cache stores key and value tensors so decoding "
            "does not recompute the whole prefix. Quantization reduces memory footprint "
            "by storing weights or cache entries at lower precision. ")
    return "\n\n".join("Paragraph %d: %s" % (i + 1, base) for i in range(n))


def build_workloads(long_ctx=False):
    """Fixed, repeatable workload suite. Greedy (temperature=0) everywhere."""
    med_prompt = ("Summarize the key idea of this document in one sentence.\n\n"
                  + make_filler_paragraphs(10))
    workloads = [
        {
            "name": "short_greedy",
            "desc": "decode speed, tiny prompt",
            "messages": [{"role": "user",
                          "content": "Reply with exactly one short sentence explaining why the sky appears blue."}],
            "max_tokens": 128,
        },
        {
            "name": "code_greedy",
            "desc": "decode speed on realistic code content",
            "messages": [{"role": "user",
                          "content": ("Write a Python function `parse_semver(s)` that parses a "
                                      "semantic versioning string into a tuple (major, minor, patch) "
                                      "and raises ValueError on invalid input. Include a docstring "
                                      "and three assert-based tests. Code only, no explanation.")}],
            "max_tokens": 384,
        },
        {
            "name": "prefill_med",
            "desc": "prefill speed, ~2-3k token prompt",
            "messages": [{"role": "user", "content": med_prompt}],
            "max_tokens": 32,
        },
    ]
    if long_ctx:
        needle = "The secret codeword for this audit is ZEBRA-42-NOVEMBER."
        long_prompt = (needle + "\n\n" + make_filler_paragraphs(120)
                       + "\n\nQuestion: what is the secret codeword? Answer with the codeword only.")
        workloads.append({
            "name": "long_needle",
            "desc": "long-context prefill + needle recall (accuracy guardrail)",
            "messages": [{"role": "user", "content": long_prompt}],
            "max_tokens": 64,
            "needle": "ZEBRA-42-NOVEMBER",
        })
    return workloads


def run_suite(url, model, workloads):
    results = []
    for wl in workloads:
        print("[bench] %s (%s) ..." % (wl["name"], wl["desc"]), flush=True)
        vram_before = vram_used_mib()
        # Pass 1: streaming (cold prompt) -> client-observed TTFT.
        srec = stream_chat(url, model, wl["messages"], wl["max_tokens"])
        # Pass 2: non-stream (prompt now cached) -> server-side decode/prefill
        # timings + full text for hashing. Decode speed is cache-independent.
        rec = batch_chat(url, model, wl["messages"], wl["max_tokens"])
        # Cold-prompt prefill from the streaming pass (pass 1 always ran before
        # the prompt entered the server's cache). The batch pass's prefill_tps
        # only covers the uncached remainder and is misleading when warm.
        rec["prefill_tps_cold"] = srec["prefill_tps"]
        rec["name"] = wl["name"]
        rec["max_tokens"] = wl["max_tokens"]
        rec["ttft_s"] = srec["ttft_s"]
        rec["stream_sha256"] = srec["sha256"]
        rec["hash_crosscheck"] = "MATCH" if rec["sha256"] == srec["sha256"] else "DIFF"
        rec["vram_used_mib_before"] = vram_before
        rec["vram_used_mib_after"] = vram_used_mib()
        if "needle" in wl:
            rec["needle_found"] = wl["needle"] in rec["text"]
        print("[bench]   decode=%s t/s ttft=%.2fs prefill=%s t/s (cold %s) cached=%s finish=%s hash=%s (%s)"
              % (rec["decode_tps"], rec["ttft_s"], rec["prefill_tps"], rec["prefill_tps_cold"],
                 rec["cached_tokens"], rec["finish_reason"], rec["sha256"][:12], rec["hash_crosscheck"]),
              flush=True)
        results.append(rec)
    return results


def _cold_prefill(r):
    """Cold-prompt prefill tok/s: recorded value, or derived from TTFT for
    result files saved before prefill_tps_cold existed."""
    if not r:
        return None
    if r.get("prefill_tps_cold"):
        return r["prefill_tps_cold"]
    pt, tt = r.get("prompt_tokens"), r.get("ttft_s")
    if pt and tt:
        return round(pt / tt, 1)
    return None


def report(results_dir):
    """Pivot every saved bench_*.json under results_dir into comparison
    tables (one row per run, one column per workload)."""
    paths = sorted(glob.glob(os.path.join(results_dir, "bench_*.json")))
    if not paths:
        print("[report] no bench_*.json files under %s" % results_dir)
        return 1
    runs = []
    for p in paths:
        try:
            with open(p) as f:
                d = json.load(f)
        except Exception as exc:
            print("[report] skipping %s: %s" % (os.path.basename(p), exc))
            continue
        d["_file"] = os.path.basename(p)
        runs.append(d)
    if not runs:
        print("[report] no readable result files under %s" % results_dir)
        return 1

    workloads = []
    for d in runs:
        for r in d.get("results", []):
            if r.get("name") not in workloads:
                workloads.append(r.get("name"))

    print("Runs in %s:" % results_dir)
    for i, d in enumerate(runs, 1):
        srv = d.get("server") or {}
        print("  %d) tag=%s model=%s n_ctx=%s build=%s file=%s"
              % (i, d.get("tag"), d.get("model"), srv.get("n_ctx"),
                 srv.get("build"), d["_file"]))

    def table(title, getter, fmt):
        print()
        print("== %s ==" % title)
        hdr = "%-36s" % "run" + "".join("%13s" % w for w in workloads)
        print(hdr)
        print("-" * len(hdr))
        for d in runs:
            label = ("%s / %s" % (d.get("tag", "?"), d.get("model", "?")))[:36]
            by = {r.get("name"): r for r in d.get("results", [])}
            line = "%-36s" % label
            for w in workloads:
                v = getter(by.get(w))
                line += "%13s" % ((fmt % v) if v is not None else "-")
            print(line)

    table("decode tok/s (server timings)", lambda r: r and r.get("decode_tps"), "%.1f")
    table("TTFT s (cold prompt, streaming pass)", lambda r: r and r.get("ttft_s"), "%.2f")
    table("cold prefill tok/s (prompt_tokens / TTFT)", _cold_prefill, "%.1f")
    print()
    print("note: the server's own prefill figure covers the uncached remainder only;")
    print("      the cold-prefill table above is prompt_tokens / TTFT from pass 1.")
    return 0


def compare(path_a, path_b):
    with open(path_a) as f:
        a = json.load(f)
    with open(path_b) as f:
        b = json.load(f)
    ra = {r["name"]: r for r in a["results"]}
    rb = {r["name"]: r for r in b["results"]}
    print("A: %s (%s)" % (a.get("tag"), a.get("timestamp")))
    print("B: %s (%s)" % (b.get("tag"), b.get("timestamp")))
    print()
    hdr = "%-14s %10s %10s %8s %10s   %s" % ("workload", "A tps", "B tps", "d tps", "d TTFT", "hash")
    print(hdr)
    print("-" * len(hdr))
    for name in ra:
        if name not in rb:
            continue
        xa, xb = ra[name], rb[name]
        ta, tb = xa.get("decode_tps"), xb.get("decode_tps")
        delta = ("%+.1f%%" % ((tb - ta) / ta * 100.0)) if (ta and tb) else "n/a"
        ha, hb = xa.get("ttft_s"), xb.get("ttft_s")
        tdelta = ("%+.1f%%" % ((hb - ha) / ha * 100.0)) if (ha and hb) else "n/a"
        same = "MATCH" if xa["sha256"] == xb["sha256"] else "DIFF"
        print("%-14s %10s %10s %8s %10s   %s" % (name, ta, tb, delta, tdelta, same))
    changed = False
    for name in ra:
        if name in rb and ra[name]["sha256"] != rb[name]["sha256"]:
            changed = True
            print("[!] %s: greedy output CHANGED between runs - investigate before adopting." % name)
        if name in rb and "needle_found" in rb[name] and not rb[name]["needle_found"]:
            print("[!] %s: NEEDLE REGRESSION in run B." % name)
    if not changed:
        print("[ok] all greedy outputs identical between runs.")


def main():
    ap = argparse.ArgumentParser(description="llama-server benchmark harness")
    ap.add_argument("--url", default=os.environ.get("BENCH_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--long", action="store_true", help="include long-context needle workload")
    ap.add_argument("--outdir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"))
    ap.add_argument("--report", nargs="?", const=DEFAULT_RESULTS_DIR,
                    default=None, metavar="DIR",
                    help="print cross-run/cross-model comparison tables")
    args = ap.parse_args()

    if args.report:
        return report(args.report)

    if args.compare:
        compare(args.compare[0], args.compare[1])
        return 0

    workloads = build_workloads(long_ctx=args.long)
    props = server_props(args.url)
    if "error" in props:
        print("[!] Cannot reach server at %s: %s" % (args.url, props["error"]), file=sys.stderr)
        return 1
    print("[bench] server: n_ctx=%s model=%s" % (props.get("n_ctx"), props.get("model_path")), flush=True)

    results = run_suite(args.url, args.model, workloads)
    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.outdir, "bench_%s_%s.json" % (stamp, args.tag))
    doc = {
        "tag": args.tag,
        "timestamp": stamp,
        "url": args.url,
        "model": args.model,
        "server": props,
        "results": results,
    }
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    print("[bench] saved: %s" % out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())