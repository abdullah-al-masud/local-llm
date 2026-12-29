# scripts/eval/eval_dashboard.py
"""Streamlit dashboard: pick local models + benchmarks, run quality evals,
watch live progress, and browse saved results.

Launch with scripts/eval/eval_dashboard.sh (creates .venv-dash on first run),
then open http://127.0.0.1:8501.

Design notes
------------
- One llama-server instance serves ONE model at a time, so evaluating several
  models requires server switches (stop -> start_server.sh -> health poll).
  Switching is OPT-IN (sidebar checkbox) and interrupts any in-flight requests
  to the eval port — do not enable it while other runs are using the server.
- Eval jobs delegate to the existing wrappers (scripts/eval/quality/
  eval_quality.sh with the 'custom' tier, scripts/eval/quality/
  eval_livecodebench.sh, scripts/eval/speed/benchmark.sh) so result layout,
  tokenizer handling, and preflight checks stay identical to CLI usage.
- Job state lives in /tmp/eval-dashboard/jobs.json (override: EVAL_DASH_STATE);
  a daemon thread executes the queue sequentially. Engine ownership is a flock
  on engine.lock — exactly one engine across Streamlit reruns, threads and
  sibling processes (Streamlit re-executes module globals on every rerun, so
  in-memory guards alone are NOT enough). State survives UI reruns and app
  reloads; a 'running' job whose process died (e.g. app restart) is
  reconciled to 'failed' (and its orphan killed).
- Progress is parsed from each job's log tail (tqdm-style "N/M" fractions).
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import types
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# --- paths / constants --------------------------------------------------------
REPO = Path(__file__).resolve().parent.parent.parent
SCRIPTS = REPO / "scripts"
EVAL_QUALITY = SCRIPTS / "eval" / "quality"
EVAL_SPEED = SCRIPTS / "eval" / "speed"
RESULTS_ROOT = REPO / "benchmarks" / "results"
STATE_DIR = Path(os.environ.get("EVAL_DASH_STATE", "/tmp/eval-dashboard"))
JOBS_FILE = STATE_DIR / "jobs.json"
LOGS_DIR = STATE_DIR / "logs"

STATE_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# --- YAML config bridge (G6) ---------------------------------------------------
# UI defaults (server port, speed profiles, eval concurrency/timeout, per-model
# VRAM targets) come from configs/settings.yaml + configs/models.yaml through
# scripts/yconf.py — the same source the wrappers use, so the dashboard cannot
# drift from them. Degrades to documented fallbacks when PyYAML or the configs
# are unavailable (the dashboard must still open).
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
try:
    import yconf  # noqa: E402
except ImportError:
    yconf = None  # type: ignore[assignment]

# Fallbacks mirror configs/settings.yaml (kept in sync by tests/test_yconf.py
# leaf-coverage only for the YAML itself; these are last-resort literals).
_FALLBACK_PORT = 8080
_FALLBACK_EVAL = {"concurrency": 2, "timeout": 900}
_FALLBACK_PROFILES = ["maxspeed", "baseline", "ngram"]
_FALLBACK_VRAM_GB = 24


def _settings() -> dict:
    if yconf is None:
        return {}
    try:
        return yconf.load_settings()
    except Exception:  # noqa: BLE001 — broken YAML must not kill the UI
        return {}


def cfg_port() -> int:
    return int((_settings().get("server") or {}).get("port", _FALLBACK_PORT))


def cfg_eval() -> dict:
    ev = {**_FALLBACK_EVAL, **(_settings().get("eval") or {})}
    return ev


def cfg_profiles() -> list[str]:
    """Speed profiles defined in settings.yaml (selectbox options)."""
    prof = _settings().get("speed_profiles") or {}
    return list(prof) or list(_FALLBACK_PROFILES)


def cfg_vram_default(model: dict | None = None) -> int:
    """VRAM target default: registry per-model value, else settings.yaml."""
    if model is not None and yconf is not None:
        try:
            entry = yconf.match_model(
                yconf.load_models(), model.get("path", ""),
                model.get("name", ""), model.get("alias", ""))
            v = (entry or {}).get("vram_target_gb")
            if v:
                return int(v)
        except Exception:  # noqa: BLE001
            pass
    v = (_settings().get("vram") or {}).get("default_target_gb")
    return int(v or _FALLBACK_VRAM_GB)


def model_caps(path: str) -> set[str]:
    """Capability tokens for a GGUF (gguf_info.py --caps; 'mtp' = draft weights)."""
    try:
        out = subprocess.run(
            ["python3", str(SCRIPTS / "gguf_info.py"), "--caps", path],
            capture_output=True, text=True, timeout=120, cwd=str(REPO))
        return set(out.stdout.split()) if out.returncode == 0 else set()
    except (subprocess.SubprocessError, OSError):
        return set()


def registry_tokenizer(m: dict) -> dict | None:
    """The model's registry `tokenizer:` pairing (None when unregistered)."""
    if yconf is None:
        return None
    try:
        entry = yconf.match_model(
            yconf.load_models(), m.get("path", ""),
            m.get("name", ""), m.get("alias", ""))
        tok = (entry or {}).get("tokenizer") or {}
        return tok or None
    except Exception:  # noqa: BLE001
        return None

LM_TASKS = [
    ("humaneval", "HumanEval — 164 Python problems, pass@1"),
    ("humaneval_plus", "HumanEval+ — HumanEval with hardened tests"),
    ("mbpp", "MBPP — 510 practical Python problems"),
    ("mbpp_plus", "MBPP+ — MBPP with rewritten tests"),
    ("gsm8k", "GSM8K — grade-school math, 5-shot CoT"),
    ("gsm8k_platinum", "GSM8K Platinum — re-annotated GSM8K"),
    ("aime25", "AIME 2025 — 30 competition math problems"),
    ("mmlu_pro", "MMLU-Pro — 12k grad-level items, 5-shot"),
    ("ifeval", "IFEval — instruction following"),
    # NOTE: lm-eval >= 0.4.10 renamed the old 'mmlu_flan_n_shot' task (it no
    # longer resolves). The generative variant is the local-completions-
    # compatible replacement (verified against installed lm-eval 0.4.13).
    ("mmlu_flan_n_shot_generative", "MMLU — broad knowledge, 5-shot"),
]
LCB_RELEASES = ["release_latest", "release_v1", "release_v2", "release_v3",
                "release_v4", "release_v5", "release_v6"]
TERMINAL_STATUSES = ("done", "failed", "cancelled")
STATUS_ICON = {"queued": "⏳", "running": "🔄", "done": "✅",
               "failed": "❌", "cancelled": "🚫"}


def _iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_job_id() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:4]


# --- job store (file-backed, thread-locked) -----------------------------------
# Streamlit re-executes this file top-to-bottom on every rerun, so module-level
# globals are re-initialized each time. The lock must live in a process-wide
# namespace instead — otherwise UI threads and engine threads end up with
# DIFFERENT lock objects and race on jobs.json.
_NS = sys.modules.get("__eval_dashboard_ns__")
if _NS is None:
    _NS = types.SimpleNamespace()
    sys.modules["__eval_dashboard_ns__"] = _NS
if not hasattr(_NS, "jobs_lock"):
    _NS.jobs_lock = threading.Lock()
_JOBS_LOCK = _NS.jobs_lock


def load_jobs() -> list[dict]:
    try:
        return json.loads(JOBS_FILE.read_text())
    except Exception:  # noqa: BLE001 — missing/corrupt state == empty queue
        return []


def save_jobs(jobs: list[dict]) -> None:
    # Unique tmp name per writer: the old fixed '.json.tmp' path raced between
    # concurrent writers and crashed the engine (FileNotFoundError on replace).
    tmp = JOBS_FILE.with_name(
        f"{JOBS_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(jobs, indent=2))
    tmp.replace(JOBS_FILE)


def update_job(job_id: str, **fields) -> None:
    with _JOBS_LOCK:
        jobs = load_jobs()
        for j in jobs:
            if j["id"] == job_id:
                j.update(fields)
        save_jobs(jobs)


def get_job(job_id: str) -> dict | None:
    return next((j for j in load_jobs() if j["id"] == job_id), None)


# --- engine (sequential background executor) ----------------------------------
# Engine ownership = flock on engine.lock: exactly one engine across ALL
# Streamlit reruns/threads/processes. The owning thread keeps the handle open
# for its lifetime; a crash releases it (finally block) so the next rerun or a
# sibling process can restart the engine.
ENGINE_LOCK_FILE = STATE_DIR / "engine.lock"


def _acquire_engine_lock():
    """Return an open handle holding the engine flock, or None if owned elsewhere."""
    fh = open(ENGINE_LOCK_FILE, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except OSError:
        fh.close()
        return None


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _engine_note(job: dict, msg: str) -> None:
    try:
        with open(job["log"], "a") as fh:
            fh.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")
    except OSError:
        pass


def _kill_group(pid: int) -> None:
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def _pgrep_llama_server() -> list[int]:
    out = subprocess.run(["pgrep", "-f", "llama-server"],
                         capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def _server_up(port: int) -> bool:
    try:
        return requests.get(f"http://127.0.0.1:{port}/v1/models",
                            timeout=3).status_code == 200
    except requests.RequestException:
        return False


def _free_vram_gb() -> float | None:
    """Free GPU memory in GB, or None when nvidia-smi is unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return int(out.stdout.strip().splitlines()[0]) / 1024.0
    except (subprocess.SubprocessError, ValueError, IndexError):
        pass
    return None


def _run_switch(job: dict) -> bool:
    """Stop the current llama-server and start the one for job['model_path'].

    Returns True when the server answers /v1/models again. Aborts early (False)
    if cancel was requested.
    """
    port = int(job["port"])
    _engine_note(job, f"switch requested -> {job.get('model_path')}")
    pids = _pgrep_llama_server()
    if pids:
        _engine_note(job, f"stopping llama-server pid(s) {pids} (SIGTERM)")
        for p in pids:
            try:
                os.kill(p, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.time() + 90
        while time.time() < deadline and _server_up(port):
            if job.get("cancel_requested"):
                return False
            time.sleep(2)
        if _server_up(port):
            _engine_note(job, "still up after 90s — SIGKILL")
            for p in _pgrep_llama_server():
                try:
                    os.kill(p, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            deadline = time.time() + 30
            while time.time() < deadline and _server_up(port):
                time.sleep(1)
        _engine_note(job, "old server stopped; waiting 5s for VRAM release")
        time.sleep(5)
    # Clamp the VRAM target to what is physically free (minus 1 GB reserve):
    # requesting more than exists made llama-server abort with a CUDA OOM core
    # dump (observed 2026-12-22: 24 GB requested, ~22 GB free on RTX 3090 Ti).
    vram = int(job["vram"])
    free = _free_vram_gb()
    if free is not None and vram > free - 1:
        clamped = max(1, int(free) - 1)
        _engine_note(job, f"VRAM clamp: requested {vram}GB but only {free:.1f}GB "
                          f"free -> asking start_server.sh for {clamped}GB")
        vram = clamped
    env = {**os.environ,
           "LLM_MODEL": job["model_path"],
           "LLM_VRAM": str(vram),
           "LLM_KV": job["kv"]}
    if job.get("ctx"):
        env["LLM_CTX"] = str(job["ctx"])
    _engine_note(job, "launching scripts/start_server.sh (non-interactive)")
    with open(job["log"], "a") as fh:
        proc = subprocess.Popen(
            ["bash", str(SCRIPTS / "start_server.sh")],
            env=env, stdout=fh, stderr=subprocess.STDOUT,
            start_new_session=True, cwd=str(REPO))
    deadline = time.time() + 1500
    while time.time() < deadline:
        if _server_up(port):
            _engine_note(job, "server healthy — switch complete")
            return True
        if job.get("cancel_requested"):
            _engine_note(job, "cancel requested during switch")
            return False
        if proc.poll() is not None:
            _engine_note(job, f"start_server.sh exited rc={proc.returncode}")
            return False
        time.sleep(5)
    _engine_note(job, "health-check timeout after 1500s")
    return False


def _reconcile_running_jobs() -> None:
    """Jobs left 'running' by a previous app instance: kill orphans, mark failed."""
    with _JOBS_LOCK:
        jobs = load_jobs()
        changed = False
        for j in jobs:
            if j["status"] == "running":
                pid = j.get("pid")
                if _pid_alive(pid):
                    _kill_group(pid)
                    _engine_note(j, f"engine restart: killing orphan pid {pid}")
                j["status"] = "failed"
                j["finished"] = _iso()
                j["rc"] = j.get("rc", -1)
                changed = True
        if changed:
            save_jobs(jobs)


def _claim_next_job() -> dict | None:
    with _JOBS_LOCK:
        jobs = load_jobs()
        for j in jobs:
            if j["status"] == "queued":
                j["status"] = "running"
                j["started"] = _iso()
                j["pid"] = None
                save_jobs(jobs)
                return j
    return None


def _run_one_job(job: dict) -> None:
    try:
        if job["kind"] == "switch":
            ok = _run_switch(job)
            cur = get_job(job["id"]) or {}
            if cur.get("cancel_requested"):
                update_job(job["id"], status="cancelled", finished=_iso())
            else:
                update_job(job["id"], status="done" if ok else "failed",
                           finished=_iso(), rc=0 if ok else 1)
            return

        with open(job["log"], "a") as fh:
            proc = subprocess.Popen(
                job["cmd"], env=job.get("env"),
                stdout=fh, stderr=subprocess.STDOUT,
                start_new_session=True, cwd=str(REPO))
        update_job(job["id"], pid=proc.pid)
        _engine_note(job, "started: " + " ".join(job["cmd"]))
        while proc.poll() is None:
            cur = get_job(job["id"]) or {}
            if cur.get("cancel_requested"):
                _kill_group(proc.pid)
                break
            time.sleep(2)
        rc = proc.wait()
        cur = get_job(job["id"]) or {}
        if cur.get("cancel_requested"):
            update_job(job["id"], status="cancelled", finished=_iso(), rc=rc)
        else:
            update_job(job["id"], status="done" if rc == 0 else "failed",
                       finished=_iso(), rc=rc)
    except Exception as exc:  # noqa: BLE001 — keep the engine alive
        _engine_note(job, f"engine error: {exc!r}")
        update_job(job["id"], status="failed", finished=_iso(), rc=-1)


def engine_loop(lock_fh) -> None:
    """Sequential queue executor; releases the engine flock when it stops/crashes."""
    try:
        try:
            _reconcile_running_jobs()
        except Exception as exc:  # noqa: BLE001 — reconcile must not kill engine
            try:
                with open(LOGS_DIR / "engine.log", "a") as fh:
                    fh.write(f"[{_iso()}] reconcile error: {exc!r}\n")
            except OSError:
                pass
        while True:
            job = _claim_next_job()
            if job is None:
                time.sleep(2)
                continue
            _run_one_job(job)
    finally:
        try:
            lock_fh.close()
        except OSError:
            pass


def ensure_engine() -> None:
    # Called on every Streamlit rerun. The flock makes this a no-op while any
    # engine (this process or a sibling dashboard) owns the queue; a crashed
    # engine releases the lock, so the next rerun transparently restarts it.
    fh = _acquire_engine_lock()
    if fh is None:
        return
    threading.Thread(target=engine_loop, args=(fh,), daemon=True,
                     name="eval-engine").start()


def cancel_job(job_id: str) -> None:
    with _JOBS_LOCK:
        jobs = load_jobs()
        for j in jobs:
            if j["id"] != job_id or j["status"] not in ("queued", "running"):
                continue
            if j["status"] == "queued":
                j["status"] = "cancelled"
                j["finished"] = _iso()
            else:
                j["cancel_requested"] = True
                if j.get("pid"):
                    _kill_group(j["pid"])
        save_jobs(jobs)


def clear_finished() -> None:
    with _JOBS_LOCK:
        jobs = load_jobs()
        save_jobs([j for j in jobs if j["status"] not in TERMINAL_STATUSES])


# --- server / model discovery ---------------------------------------------------
def probe_server(port: int) -> dict | None:
    try:
        r = requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=3)
        if r.status_code != 200:
            return None
        body = r.json()
        data = body.get("data") or body.get("models") or []
        if not data:
            return None
        d = data[0]
        meta = d.get("meta") or {}
        return {
            "id": d.get("id") or d.get("name") or "?",
            "aliases": [a for a in (d.get("aliases") or []) if a],
            "ftype": meta.get("ftype", ""),
            "n_ctx": meta.get("n_ctx"),
        }
    except (requests.RequestException, ValueError):
        return None


@st.cache_data(ttl=300, show_spinner=False)
def discover_models() -> list[dict]:
    try:
        out = subprocess.run(
            ["bash", str(SCRIPTS / "list_models.sh"), "--json"],
            capture_output=True, text=True, timeout=120, cwd=str(REPO))
        return json.loads(out.stdout) if out.returncode == 0 else []
    except (subprocess.SubprocessError, json.JSONDecodeError):
        return []


def model_label(m: dict) -> str:
    return f"{m['name']} · {m['quant']} · {m['size_label']}"


def model_tag(m: dict) -> str:
    slug = m.get("alias", "").split(",")[0].strip()
    return slug or re.sub(r"[^a-z0-9]+", "-", m["name"].lower()).strip("-")


def is_served(m: dict, served: dict | None) -> bool:
    """Best-effort: does the currently-served model match this GGUF?

    The server always adds the 'coder-primary' alias, so it is ignored here;
    matching uses the model's own aliases from GGUF discovery.
    """
    if not served:
        return False
    served_ids = {served["id"].lower()} | {a.lower() for a in served["aliases"]}
    served_ids.discard("coder-primary")
    alias_set = {a.strip().lower() for a in m.get("alias", "").split(",") if a.strip()}
    return bool(served_ids & alias_set)


# --- job builders ---------------------------------------------------------------
def _base_job(kind: str, tag: str, label: str) -> dict:
    jid = _new_job_id()
    return {
        "id": jid, "kind": kind, "model": tag, "label": label,
        "log": str(LOGS_DIR / f"{jid}.log"),
        "cmd": None, "env": None, "pid": None, "status": "queued",
        "created": _iso(), "started": None, "finished": None, "rc": None,
        "cancel_requested": False,
    }


def make_switch_job(m: dict, port: int, vram: int, kv: str, ctx: int) -> dict:
    job = _base_job("switch", model_tag(m),
                    f"switch server → {m['name']} ({m['quant']})")
    job.update({"model_path": m["path"], "port": port, "vram": vram,
                "kv": kv, "ctx": ctx or None})
    return job


def make_lmeval_job(tag: str, port: int, tasks: list[str], opts: dict) -> dict:
    job = _base_job("lmeval", tag, "lm-eval: " + "+".join(tasks))
    cmd = ["bash", str(EVAL_QUALITY / "eval_quality.sh"), "custom"]
    if opts["limit"]:
        cmd += ["--limit", str(opts["limit"])]
    env = {**os.environ,
           "EVAL_PORT": str(port), "EVAL_MODEL": tag,
           "EVAL_TASKS": " ".join(tasks),
           "EVAL_CONCURRENCY": str(opts["concurrency"]),
           "EVAL_TIMEOUT": str(opts["timeout"]),
           "EVAL_ACK_CACHE_EVICTION": "1" if opts.get("ack") else "0"}
    if opts["tokenizer"]:
        env["EVAL_TOKENIZER"] = opts["tokenizer"]
    job.update({"cmd": cmd, "env": env})
    return job


def make_lcb_job(tag: str, port: int, mode: str, release: str,
                 ack: bool = False) -> dict:
    job = _base_job("lcb", tag, f"LiveCodeBench {mode} ({release})")
    job.update({
        "cmd": ["bash", str(EVAL_QUALITY / "eval_livecodebench.sh"), mode],
        "env": {**os.environ, "LCB_PORT": str(port), "LCB_MODEL": tag,
                "LCB_RELEASE": release,
                "LCB_ACK_CACHE_EVICTION": "1" if ack else "0"},
    })
    return job


def make_speed_job(tag: str, port: int, bench_tag: str, ack: bool) -> dict:
    job = _base_job("speed", tag, f"speed bench: {bench_tag}")
    job.update({
        "cmd": ["bash", str(EVAL_SPEED / "benchmark.sh"), bench_tag],
        "env": {**os.environ,
                "BENCH_URL": f"http://127.0.0.1:{port}",
                "BENCH_MODEL": tag,
                "BENCH_ACK_CACHE_EVICTION": "1" if ack else "0"},
    })
    return job


# --- progress / log helpers ------------------------------------------------------
def parse_progress(log_path: str) -> dict | None:
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as fh:
            fh.seek(max(0, size - 16384))
            tail = fh.read().decode("utf-8", "replace")
    except OSError:
        return None
    matches = re.findall(r"(\d{1,7})\s*/\s*(\d{1,7})", tail)
    if not matches:
        return None
    done, total = int(matches[-1][0]), int(matches[-1][1])
    if total <= 0 or done > total:
        return None
    return {"done": done, "total": total, "pct": done / total}


def tail_lines(log_path: str, n: int = 40) -> str:
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as fh:
            fh.seek(max(0, size - 32768))
            text = fh.read().decode("utf-8", "replace")
        lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
        return "\n".join(lines[-n:])
    except OSError:
        return "(no log yet)"


def _elapsed(job: dict) -> str:
    if not job.get("started"):
        return "-"
    start = datetime.fromisoformat(job["started"])
    end = datetime.fromisoformat(job["finished"]) if job.get("finished") \
        else datetime.now()
    secs = int((end - start).total_seconds())
    return f"{secs // 60}m{secs % 60:02d}s"


# --- results scanning -------------------------------------------------------------
def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _stamp_to_date(run: str) -> str:
    m = re.match(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})", run)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}:{m.group(6)}" if m else ""


def scan_results() -> pd.DataFrame:
    rows = []
    for f in sorted(RESULTS_ROOT.glob("eval/**/results_*.json"),
                    key=_mtime, reverse=True):
        rel = f.relative_to(RESULTS_ROOT).parts  # eval/<tag>/<run>/[<model>/]file
        if len(rel) < 3:
            continue
        tag, run = rel[1], rel[2]
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        date_raw = d.get("date", "")
        if isinstance(date_raw, (int, float)):
            date = datetime.fromtimestamp(date_raw).strftime("%Y-%m-%d %H:%M:%S")
        else:
            date = str(date_raw)[:19].replace("T", " ")
        results = d.get("results")
        if not isinstance(results, dict):
            continue
        for task, metrics in results.items():
            if not isinstance(metrics, dict):
                continue
            for k, v in metrics.items():
                if (isinstance(v, (int, float)) and not isinstance(v, bool)
                        and "_stderr" not in k and k != "sample_len"):
                    rows.append({"kind": "lm-eval", "model": tag, "run": run,
                                 "benchmark": task, "metric": k,
                                 "value": round(float(v), 4), "date": date,
                                 "n_problems": None, "path": str(f)})
    for f in sorted(RESULTS_ROOT.glob("livecodebench/*/*/Scenario.*_eval.json"),
                    key=_mtime, reverse=True):
        rel = f.relative_to(RESULTS_ROOT).parts  # livecodebench/<tag>/<run>/file
        if len(rel) < 3:
            continue
        tag, run = rel[1], rel[2]
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not (isinstance(d, list) and d and isinstance(d[0], dict)):
            continue
        acc = d[0].get("pass@1")
        if not isinstance(acc, (int, float)):
            continue
        detail = d[0].get("detail", {}).get("pass@1", {})
        rows.append({"kind": "livecodebench", "model": tag, "run": run,
                     "benchmark": "codegeneration", "metric": "pass@1",
                     "value": round(float(acc), 4),
                     "date": _stamp_to_date(run),
                     "n_problems": len(detail) if isinstance(detail, dict) else None,
                     "path": str(f)})
    # Inference-speed runs: benchmarks/results/bench_<stamp>_<tag>.json
    for f in sorted(RESULTS_ROOT.glob("bench_*.json"),
                    key=_mtime, reverse=True):
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(d, dict):
            continue
        model = str(d.get("model") or "?")
        run = str(d.get("tag") or f.stem)
        ts = str(d.get("timestamp") or "")
        date = (f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}:{ts[13:15]}"
                if len(ts) >= 14 else "")
        for r in d.get("results") or []:
            if not isinstance(r, dict):
                continue
            for metric in ("decode_tps", "ttft_s", "prefill_tps"):
                v = r.get(metric)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    rows.append({"kind": "speed", "model": model, "run": run,
                                 "benchmark": str(r.get("name") or "?"),
                                 "metric": metric, "value": round(float(v), 4),
                                 "date": date, "n_problems": None,
                                 "path": str(f)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("date", ascending=False).reset_index(drop=True)
    return df


# --- UI -------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Local LLM Eval Dashboard",
                       page_icon="📊", layout="wide")
    ensure_engine()

    # ---- sidebar: server ----
    with st.sidebar:
        st.header("🖥️ Server")
        port = st.number_input("llama-server port", min_value=1024,
                               max_value=65535, value=cfg_port(), step=1,
                               help="Default from configs/settings.yaml "
                                    "server.port.")
        served = probe_server(int(port))
        if served:
            st.success(f"Serving: **{served['id']}**"
                       + (f" — {served['ftype']}" if served["ftype"] else ""))
            st.caption("aliases: " + ", ".join(served["aliases"]))
        else:
            st.error(f"No llama-server responding on :{port}")
            st.caption("Start one with ./scripts/start_server.sh")

        st.header("🧠 Models")
        models = discover_models()
        if st.button("🔄 Refresh model list"):
            st.cache_data.clear()
            st.rerun()
        if not models:
            st.warning("No GGUF models discovered (scripts/list_models.sh).")
            selected_models = []
        else:
            labels = {model_label(m): m for m in models}
            served_match = next((m for m in models if is_served(m, served)), None)
            default = [model_label(served_match)] if served_match else []
            chosen = st.multiselect(
                "Models to eval (sequential)", list(labels),
                default=[d for d in default if d in labels])
            selected_models = [labels[c] for c in chosen]

            auto_switch = st.checkbox(
                "Auto-switch server between models", value=False,
                help="Stops the current llama-server and loads the next model "
                     "via start_server.sh. Interrupts any in-flight requests!")
            vram_default = cfg_vram_default(
                selected_models[0] if selected_models else None)
            vram, kv, ctx = vram_default, cfg_profiles()[0], 0
            if auto_switch:
                st.warning("⚠️ Switching STOPS the running server (in-flight "
                           "requests are interrupted) and takes minutes for "
                           "large models.")
                vram = st.number_input("VRAM target (GB)", 1, 128, vram_default,
                                       help="Default: the model's registry "
                                            "vram_target_gb (models.yaml), "
                                            "else settings.yaml "
                                            "vram.default_target_gb.")
                profiles = cfg_profiles()
                kv = st.selectbox("KV / speed mode", profiles, 0,
                                  help="Profiles from settings.yaml "
                                       "speed_profiles. maxspeed needs MTP "
                                       "draft weights in the model (probed "
                                       "below); non-MTP models fall back "
                                       "with a note at launch.")
                # Capability gate (G6): warn when the chosen mode needs MTP
                # but a selected model has no draft weights. The launcher
                # itself falls back gracefully — this just surfaces it early.
                if "maxspeed" in (kv,):
                    for m in selected_models:
                        if "mtp" not in model_caps(m["path"]):
                            st.warning(f"⚠️ **{m['name']}** ships no MTP draft "
                                       "weights — maxspeed will fall back to "
                                       "baseline at launch.")
                ctx = st.number_input("Context override (0 = script default)",
                                      0, 1048576, 0, step=4096)

        st.header("📋 Benchmarks")
        task_names = [t for t, _ in LM_TASKS]
        task_desc = dict(LM_TASKS)
        tasks = st.multiselect("lm-eval tasks", task_names,
                               format_func=lambda t: task_desc.get(t, t))
        lcb_on = st.checkbox("LiveCodeBench (code generation)")
        lcb_mode, lcb_release = "smoke", "release_latest"
        if lcb_on:
            lcb_mode = st.radio("LCB mode", ["smoke", "full"], horizontal=True,
                                help="smoke = 15 problems (--debug); "
                                     "full = whole release")
            lcb_release = st.selectbox("LCB release", LCB_RELEASES)
        st.caption("GPQA Diamond excluded — gated HF dataset.")

        st.header("⚡ Inference speed")
        speed_on = st.checkbox(
            "Speed benchmark (benchmark.sh)",
            help="Runs the fixed workload suite (decode tok/s, TTFT, prefill) "
                 "against the server above; results land in "
                 "benchmarks/results/bench_<stamp>_<tag>.json")
        speed_tag = "dashboard"
        if speed_on:
            speed_tag = st.text_input("Run tag", "dashboard",
                                      help="Saved as part of "
                                           "bench_<stamp>_<tag>.json")

        st.header("⚙️ Options")
        _ev = cfg_eval()
        limit = st.number_input("--limit (0 = full benchmark)", 0, 100000, 0,
                                step=5, help="Caps samples per task "
                                "(lm-eval only).")
        concurrency = st.number_input("lm-eval concurrency", 1, 32,
                                      int(_ev["concurrency"]),
                                      help="Default: settings.yaml eval.concurrency.")
        timeout = st.number_input("lm-eval per-request timeout (s)", 30, 7200,
                                  int(_ev["timeout"]),
                                  help="Default: settings.yaml eval.timeout.")
        tokenizer = st.text_input(
            "Tokenizer (local path or HF repo id)",
            help="Blank = the model's registry tokenizer pairing "
            "(models.yaml `tokenizer:`), resolved by eval_quality.sh from "
            "the served model; missing dirs are auto-downloaded, and a "
            "model with no pairing fails loudly instead of silently using "
            "another model's tokenizer.")
        ack_cache = st.checkbox(
            "Acknowledge prompt-cache eviction", value=True,
            help="Eval/bench traffic evicts the live server's warm "
                 "--cache-prompt slot. Unchecked: the wrappers abort against "
                 ":8080 in non-interactive mode (their cache guard).")

        can_run = bool(selected_models) and (bool(tasks) or lcb_on or speed_on)
        queue_clicked = st.button("▶ Queue runs", type="primary",
                                  disabled=not can_run, width="stretch")
        if not selected_models:
            st.caption("Select at least one model.")
        elif not (tasks or lcb_on or speed_on):
            st.caption("Select at least one benchmark.")

    # ---- queueing ----
    if queue_clicked:
        jobs, warnings = [], []
        for m in selected_models:
            tag = model_tag(m)
            matched = is_served(m, served)
            if not matched:
                if not auto_switch:
                    warnings.append(
                        f"**{tag}**: not the model being served — skipped "
                        "(enable auto-switch to run it).")
                    continue
                jobs.append(make_switch_job(m, int(port), int(vram), kv, int(ctx)))
            if tasks:
                if not tokenizer.strip():
                    # G1: the wrapper resolves the tokenizer from the model's
                    # registry pairing; warn only when that pairing is missing
                    # (the run would then fail loudly at preflight).
                    if registry_tokenizer(m) is None and yconf is not None:
                        warnings.append(
                            f"**{tag}**: lm-eval tokenizer left blank and no "
                            "registry `tokenizer:` pairing — the run will "
                            "abort at preflight. Enter a tokenizer path/repo "
                            "or add the pairing to models.yaml.")
                jobs.append(make_lmeval_job(tag, int(port), tasks, {
                    "limit": int(limit), "concurrency": int(concurrency),
                    "timeout": int(timeout), "tokenizer": tokenizer.strip(),
                    "ack": ack_cache}))
            if lcb_on:
                jobs.append(make_lcb_job(tag, int(port), lcb_mode, lcb_release,
                                         ack=ack_cache))
            if speed_on:
                jobs.append(make_speed_job(tag, int(port),
                                           speed_tag.strip() or "dashboard",
                                           ack_cache))
        if jobs:
            with _JOBS_LOCK:
                save_jobs(load_jobs() + jobs)
            st.session_state.flash = (
                f"Queued {len(jobs)} job(s): " + "; ".join(j["label"] for j in jobs))
        if warnings:
            st.session_state.flash_warn = warnings
        st.rerun()

    # ---- main area ----
    st.title("📊 Local LLM Eval Dashboard")
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)
    warns = st.session_state.pop("flash_warn", None)
    for w in warns or []:
        st.warning(w)

    tab_runs, tab_results = st.tabs(["🔄 Runs", "📈 Results"])

    with tab_runs:
        @st.fragment(run_every="3s")
        def runs_panel() -> None:
            jobs = load_jobs()
            if not jobs:
                st.info("No jobs yet — pick models + benchmarks in the sidebar "
                        "and hit **Queue runs**.")
                return
            counts = {s: sum(1 for j in jobs if j["status"] == s)
                      for s in ("queued", "running", "done", "failed", "cancelled")}
            c = st.columns(5)
            for col, (s, n) in zip(c, counts.items()):
                col.metric(f"{STATUS_ICON.get(s, '')} {s}", n)
            df = pd.DataFrame([{
                "id": j["id"][-9:], "model": j["model"], "benchmark": j["label"],
                "status": f"{STATUS_ICON.get(j['status'], '')} {j['status']}",
                "elapsed": _elapsed(j), "rc": j.get("rc"),
            } for j in jobs])
            st.dataframe(df, width="stretch", hide_index=True,
                         height=min(400, 40 + 35 * len(jobs)))

            for j in [j for j in jobs if j["status"] == "running"]:
                st.subheader(f"{STATUS_ICON['running']} {j['label']}")
                prog = parse_progress(j["log"])
                if prog:
                    st.progress(prog["pct"],
                                text=f"{prog['done']}/{prog['total']} "
                                     f"({prog['pct']:.0%})")
                else:
                    st.progress(0.0, text="starting / no progress yet…")
                st.code(tail_lines(j["log"]), language="text", height=260)
                st.button("🚫 Cancel job", key=f"cancel_{j['id']}",
                          on_click=cancel_job, args=(j["id"],))

            queued = [j for j in jobs if j["status"] == "queued"]
            if queued:
                st.caption("Up next: " + " → ".join(j["label"] for j in queued))
            if any(j["status"] in TERMINAL_STATUSES for j in jobs):
                st.button("🧹 Clear finished jobs", on_click=clear_finished)
            st.caption(f"State: {JOBS_FILE} · logs: {LOGS_DIR}")

        runs_panel()

    with tab_results:
        st.subheader("Saved results")
        df = scan_results()
        if df.empty:
            st.info("No results yet under benchmarks/results/.")
        else:
            f_models = st.multiselect("Filter models",
                                      sorted(df["model"].unique().tolist()))
            f_kinds = st.multiselect("Filter kind",
                                     sorted(df["kind"].unique().tolist()),
                                     default=sorted(df["kind"].unique().tolist()))
            fdf = df
            if f_models:
                fdf = fdf[fdf["model"].isin(f_models)]
            if f_kinds:
                fdf = fdf[fdf["kind"].isin(f_kinds)]
            show = fdf.drop(columns=["path"])
            st.dataframe(show, width="stretch", hide_index=True,
                         height=min(600, 40 + 35 * len(show)))
            st.download_button("⬇️ Download CSV",
                               fdf.to_csv(index=False).encode(),
                               "eval_results.csv", "text/csv")
            with st.expander("Raw result files"):
                for p in sorted(set(fdf["path"])):
                    st.code(p, language="text")

            # Quality pivot: primary metric per (model, benchmark), latest run.
            pref = ["pass@1", "exact_match", "acc", "weighted_avg", "f1"]

            def _rank(m) -> int:
                for i, p in enumerate(pref):
                    if str(m).startswith(p):
                        return i
                return len(pref) + 1

            qdf = fdf[fdf["kind"].isin(["lm-eval", "livecodebench"])]
            # lm-eval also emits per-subject subtasks (mmlu_pro_biology, ...);
            # keep only aggregate benchmark rows in the pivot.
            qdf = qdf[~qdf["benchmark"].str.startswith("mmlu_pro_")]
            best: dict = {}
            for _, row in qdf.iterrows():
                key = (row["model"], row["benchmark"])
                cur = best.get(key)
                cand = (-_rank(row["metric"]), str(row["date"]))
                if cur is None or cand > cur[0]:
                    best[key] = (cand, row)
            if best:
                piv = {}
                for (model, bench), (_, row) in best.items():
                    piv.setdefault(model, {})[bench] = round(
                        float(row["value"]) * 100, 1)
                pdf = pd.DataFrame(piv).T.sort_index()
                pdf.index.name = "model"
                st.subheader("Quality pivot (% — latest run per model+benchmark)")
                st.dataframe(pdf, width="stretch")

        # README sync (reads saved result files only — never touches the server)
        st.subheader("📄 README sync")
        st.caption("Regenerate the auto-generated README tables from the saved "
                   "results below.")
        c1, c2 = st.columns(2)
        if c1.button("⚡ Sync speed table"):
            r1 = subprocess.run(
                ["python3", str(EVAL_SPEED / "bench_summary.py"),
                 "--presentation"],
                cwd=str(REPO), capture_output=True, text=True)
            r2 = subprocess.run(
                ["python3", str(EVAL_SPEED / "update_readme_benchmarks.py")],
                cwd=str(REPO), capture_output=True, text=True)
            ok = r1.returncode == 0 and r2.returncode == 0
            msg = ((r2.stdout or "") + (r2.stderr or "")
                   + (r1.stderr or "")).strip()
            (st.success if ok else st.error)(msg[-2000:] or "done")
        if c2.button("📊 Sync quality table"):
            r = subprocess.run(
                ["python3", str(EVAL_QUALITY / "update_readme_quality.py")],
                cwd=str(REPO), capture_output=True, text=True)
            msg = ((r.stdout or "") + (r.stderr or "")).strip()
            (st.success if r.returncode == 0 else st.error)(msg[-2000:] or "done")


if __name__ == "__main__":
    main()