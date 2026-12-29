#!/usr/bin/env python3
# scripts/gguf_info.py
"""GGUF metadata header reader — no model load, no llama.cpp dependency.

Reads only the GGUF key/value header (which sits at the front of every GGUF
file, before the tensor data) to report architecture, layer count, context
length, quantization label, size label, and on-disk size. This lets
start_server.sh and benchmark.sh discover whatever models exist in
MODEL_DIR (LOCAL_LLM_MODEL_DIR) instead of hardcoding a roster.

Python 3.8+, stdlib only.

Usage:
  python3 scripts/gguf_info.py FILE.gguf [FILE2 ...]     # JSON object per file
  python3 scripts/gguf_info.py --all MODEL_DIR [DIR2...]  # grouped JSON list
  python3 scripts/gguf_info.py --all --tsv DIR [DIR2...]  # TSV rows for bash
  python3 scripts/gguf_info.py --all --tsv --row N DIR    # single row (1-based)
  python3 scripts/gguf_info.py --caps FILE.gguf          # capability tokens
                                                         # ('mtp' = ships MTP
                                                         #  draft weights)

TSV columns: path, display_name, arch, quant, size_gb, layers, ctx, alias
(empty string where metadata is unavailable; split GGUFs are grouped and the
first shard is used as the loadable entry point).

Multiple directories are scanned and merged (deduplicated by path) so models
can live on different disks — scripts/start_server.sh passes MODEL_DIR plus
the registry-declared `search_dirs` from configs/models.yaml.

Aliases come from the models.yaml registry (`alias:` field of the matching
entry) when PyYAML + the config are available — the single source of truth
that replaced the old hardcoded roster. Without them, alias_for()'s built-in
fallbacks (filename stem + three historical aliases) apply.
"""
import argparse
import json
import os
import re
import struct
import sys

SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

# Vision projector files (llama.cpp multimodal, e.g. mmproj-F16.gguf for
# Qwen4-35B-A3B). They are not standalone models — discovery skips them;
# start_server.sh attaches them to the matching base model via --mmproj.
MMPROJ_RE = re.compile(r"^mmproj[-_].*\.gguf$", re.IGNORECASE)
DRAFT_RE = re.compile(r"^dflash[-_].*\.gguf$", re.IGNORECASE)

# Quantization token in the filename, e.g. Q4_K_M, UD-IQ4_XS, Q8_0, BF16.
# Filename wins over general.file_type because newer llama.cpp builds and
# Unsloth UD quants use enum values that are not stably named across versions.
QUANT_TOKEN_RE = re.compile(
    r"(UD-)?(?:IQ[0-9]+_[A-Z0-9]+|Q[0-9]_K_[SML]|Q[0-9]_K|Q[0-9]_[01]|BF16|F32|F16)")

# Stable gguf general.file_type values only (0-20 per gguf-py constants).
# Higher/newer enum values are left unnamed rather than guessed.
FILE_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1",
    7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS",
}

# KV value types (GGUF spec): scalars, string, array.
SCALAR_TYPES = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("<H", 2),  # UINT16
    3: ("<h", 2),  # INT16
    4: ("<I", 4),  # UINT32
    5: ("<i", 4),  # INT32
    6: ("<f", 4),  # FLOAT32
    7: ("?", 1),   # BOOL
    10: ("<Q", 8), # UINT64
    11: ("<q", 8), # INT64
    12: ("<d", 8), # FLOAT64
}
STRING_TYPE = 8
ARRAY_TYPE = 9

# Arrays larger than this are recorded as {"__array_len__": n} and skipped
# (e.g. tokenizer vocab tables) so header parsing stays fast and memory-safe.
ARRAY_SKIP_THRESHOLD = 128


class GGUFReader:
    """Sequential reader for the GGUF header + KV metadata section."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        magic = self.f.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file (bad magic %r)" % magic)
        (self.version,) = struct.unpack("<I", self.f.read(4))
        if self.version not in (1, 2, 3):
            raise ValueError("unsupported GGUF version %d" % self.version)
        self.v1 = self.version == 1
        count_fmt = "<I" if self.v1 else "<Q"
        self.tensor_count = struct.unpack(
            count_fmt, self.f.read(4 if self.v1 else 8))[0]
        self.kv_count = struct.unpack(
            count_fmt, self.f.read(4 if self.v1 else 8))[0]

    def close(self):
        self.f.close()

    def _uint(self, fmt):
        (v,) = struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))
        return v

    def _skip_string(self):
        n = self._uint("<I" if self.v1 else "<Q")
        self.f.seek(n, os.SEEK_CUR)

    def _string(self):
        n = self._uint("<I" if self.v1 else "<Q")
        return self.f.read(n).decode("utf-8", "replace")

    def _value(self, vtype):
        if vtype in SCALAR_TYPES:
            fmt = SCALAR_TYPES[vtype][0]
            return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
        if vtype == STRING_TYPE:
            return self._string()
        if vtype == ARRAY_TYPE:
            elem = self._uint("<I")
            count = self._uint("<I" if self.v1 else "<Q")
            if count > ARRAY_SKIP_THRESHOLD:
                if elem == STRING_TYPE:
                    for _ in range(count):
                        self._skip_string()
                elif elem in SCALAR_TYPES:
                    self.f.seek(count * SCALAR_TYPES[elem][1], os.SEEK_CUR)
                else:
                    raise ValueError("unsupported large-array element type %d" % elem)
                return {"__array_len__": count}
            return [self._value(elem) for _ in range(count)]
        raise ValueError("unknown GGUF value type %d" % vtype)

    def read_metadata(self):
        kv = {}
        for _ in range(self.kv_count):
            key = self._string()
            vtype = self._uint("<I")
            kv[key] = self._value(vtype)
        return kv

    def iter_tensor_names(self):
        """Yield tensor names from the tensor-info directory (after metadata).

        Each entry: name (str), n_dims (uint32), dims (uint64 * n_dims),
        type (uint32), offset (uint64). Only the name is kept; the rest is
        skipped so this stays fast on multi-GB files.
        """
        len_fmt = "<I" if self.v1 else "<Q"
        for _ in range(self.tensor_count):
            n = self._uint(len_fmt)
            name = self.f.read(n).decode("utf-8", "replace")
            nd = self._uint("<I")
            self.f.seek(nd * 8, os.SEEK_CUR)   # dims: uint64 each
            self.f.seek(4 + 8, os.SEEK_CUR)    # type (uint32) + offset (uint64)
            yield name


def _shard_group(path):
    """All sibling shard paths for a split GGUF (a single file returns itself).

    MTP draft weights can live in any shard, so capability scans must cover
    the whole group, not just the first shard (the loadable entry point).
    """
    m = SHARD_RE.search(path)
    if not m:
        return [path]
    prefix = path[:m.start()]
    total = int(m.group(2))
    group = []
    for i in range(1, total + 1):
        p = "%s-%05d-of-%05d.gguf" % (prefix, i, total)
        if os.path.isfile(p):
            group.append(p)
    return group or [path]


def detect_caps(path):
    """Capability tokens for a model, scanned from GGUF tensor directories.

    'mtp' — the file (or its shards) contain MTP/nextn draft weights, i.e.
    llama.cpp can run --spec-type draft-mtp against this checkpoint without a
    separate draft model. Detection is by tensor name (authoritative; matches
    LLM_TENSOR_NEXTN_* / mtp_* names in src/models/qwen4exp.cpp), never by
    filename heuristic. Verified: Qwen4-35B-A3B GGUFs report mtp; Muse,
    Kimi-Linear and GLM checkpoints report none.
    """
    caps = set()
    for p in _shard_group(path):
        try:
            reader = GGUFReader(p)
        except Exception:
            continue  # unreadable shard: degrade, don't fail the scan
        try:
            reader.read_metadata()
            for name in reader.iter_tensor_names():
                ln = name.lower()
                if "mtp" in ln or "nextn" in ln:
                    caps.add("mtp")
                    break
        finally:
            reader.close()
        if "mtp" in caps:
            break
    return sorted(caps)


def alias_for_basename(basename):
    """Built-in fallback alias when the registry is unavailable or unmatched.

    Keeps the historical aliases used by docs/benchmarks for the reference
    roster; anything else gets the lowercased filename stem (shard suffix
    stripped, spaces -> dashes). The models.yaml registry (`alias:` field) is
    the single source of truth — see alias_for(); these three entries only
    cover environments without PyYAML or models absent from the registry.
    """
    lf = basename.lower()
    if "qwen4-35b-a3b" in lf:
        return "qwen4-35b-a3b,qwen4"
    if "deepseek-r1-distill" in lf:
        return "deepseek-r1-distill-qwen-32b"
    if "qwen2.5-coder-32b" in lf:
        return "qwen2.5-coder-32b-instruct"
    stem = SHARD_RE.sub("", basename)
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    return re.sub(r"\s+", "-", stem).lower()


# Registry-backed alias resolution (configs/models.yaml via scripts/yconf.py).
# Loaded lazily and cached; degrades to the built-in fallbacks when PyYAML or
# the config files are unavailable, so discovery never fails on config issues.
_YCONF = None
_REGISTRY = None
_REGISTRY_TRIED = False


def _load_registry():
    global _YCONF, _REGISTRY, _REGISTRY_TRIED
    if not _REGISTRY_TRIED:
        _REGISTRY_TRIED = True
        try:
            scripts_dir = os.path.dirname(os.path.abspath(__file__))
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import yconf  # noqa: PLC0415 — optional dependency by design
            _YCONF = yconf
            _REGISTRY = yconf.load_models()
        except Exception:
            _YCONF, _REGISTRY = None, None
    return _YCONF, _REGISTRY


def alias_for(path, name=""):
    """Server alias for a model file: registry first, built-ins as fallback.

    The models.yaml registry entry matching path/name (same matcher the
    launcher uses) supplies `alias:` — the single source of truth that
    replaced the hardcoded roster. Unregistered files, entries without an
    alias, or environments without PyYAML fall back to alias_for_basename().
    """
    yconf, cfg = _load_registry()
    if yconf is not None and cfg is not None:
        try:
            entry = yconf.match_model(cfg, path, name, "")
            if entry is not None and entry.get("alias"):
                return str(entry["alias"])
        except Exception:
            pass  # degrade to built-in fallbacks, never fail discovery
    return alias_for_basename(os.path.basename(path))


def _int_or_none(kv, *keys):
    for k in keys:
        v = kv.get(k)
        if isinstance(v, int):
            return v
    return None


def model_info(path):
    """Metadata dict for one GGUF file. Raises on unreadable/non-GGUF."""
    reader = GGUFReader(path)
    try:
        kv = reader.read_metadata()
    finally:
        reader.close()
    arch = kv.get("general.architecture")
    if not isinstance(arch, str):
        arch = "?"
    file_type = kv.get("general.file_type")
    # Prefer the quantization token in the filename (stable across builds);
    # fall back to the general.file_type enum for the well-known values.
    quant = None
    base = os.path.basename(path)
    m = QUANT_TOKEN_RE.search(base)
    if m:
        quant = m.group(0)
    elif isinstance(file_type, int):
        quant = FILE_TYPE_NAMES.get(file_type)
        if quant is None:
            quant = "type_%d" % file_type
    name = kv.get("general.name")
    if not isinstance(name, str) or not name:
        name = SHARD_RE.sub("", os.path.basename(path))
    size_label = kv.get("general.size_label")
    return {
        "path": path,
        "name": name,
        "arch": arch,
        "quant": quant,
        "file_type": file_type if isinstance(file_type, int) else None,
        "size_label": size_label if isinstance(size_label, str) else None,
        # Newer gguf files use {arch}.block_count; older ones layer_count.
        "layers": _int_or_none(kv, "%s.block_count" % arch,
                               "%s.layer_count" % arch,
                               "llama.block_count", "llama.layer_count",
                               "block_count", "layer_count"),
        "ctx_len": _int_or_none(kv, "%s.context_length" % arch,
                                "llama.context_length", "context_length"),
        "bytes": os.path.getsize(path),
        "alias": alias_for(path, name),
    }


def scan_dir(root, depth=3):
    """Discover models under root, grouping split GGUF shards.

    Returns one entry per model: split shards are represented by their first
    shard path (llama-server resolves siblings) with bytes summed across all
    parts. Entries with unparseable metadata degrade to filename-only info
    instead of disappearing.
    """
    shards = {}   # (directory, prefix, total) -> list of (part_number, path)
    singles = []  # standalone .gguf paths
    root = os.path.abspath(root)
    root_depth = root.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(root):
        # prune descending depth
        if dirpath.rstrip(os.sep).count(os.sep) - root_depth >= depth:
            dirnames[:] = []
            continue
        # skip hidden dirs
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in sorted(filenames):
            if not fn.lower().endswith(".gguf"):
                continue
            if MMPROJ_RE.match(fn) or DRAFT_RE.match(fn):
                continue
            full = os.path.join(dirpath, fn)
            m = SHARD_RE.search(fn)
            if m:
                shards.setdefault((dirpath, fn[:m.start()], int(m.group(2))), []).append(
                    (int(m.group(1)), full))
            else:
                singles.append(full)

    entries = []
    for (directory, prefix, expected), parts in shards.items():
        parts.sort()
        if [part for part, _ in parts] != list(range(1, expected + 1)):
            print("[!] skipping incomplete GGUF shard set: %s" %
                  os.path.join(directory, prefix), file=sys.stderr)
            continue
        first = parts[0][1]
        total = 0
        for _, p in parts:
            try:
                total += os.path.getsize(p)
            except OSError:
                pass
        info = _info_safe(first)
        info["bytes"] = total
        info["shard_count"] = len(parts)
        info["path"] = first
        entries.append(info)
    for p in singles:
        info = _info_safe(p)
        info["shard_count"] = 1
        entries.append(info)

    entries.sort(key=lambda e: e["name"].lower())
    return entries


def scan_dirs(roots, depth=3):
    """Discover models across several roots, merged and deduplicated by path.

    scripts/start_server.sh / list_models.sh / benchmark scripts pass MODEL_DIR
    plus the registry-declared `search_dirs` (configs/models.yaml) so models
    can live on different disks (SSD for hot models, HDD for bulk).
    """
    seen = {}
    for root in roots:
        for entry in scan_dir(root, depth=depth):
            key = os.path.abspath(entry["path"])
            if key not in seen:
                seen[key] = entry
    out = sorted(seen.values(), key=lambda e: e["name"].lower())
    return out


def _info_safe(path):
    try:
        return model_info(path)
    except Exception as exc:  # degrade gracefully; still list the file
        name = SHARD_RE.sub("", os.path.basename(path))
        return {
            "path": path,
            "name": name,
            "arch": "?",
            "quant": None,
            "file_type": None,
            "size_label": None,
            "layers": None,
            "ctx_len": None,
            "bytes": os.path.getsize(path) if os.path.exists(path) else 0,
            "alias": alias_for(path, name),
            "warning": str(exc),
        }


def _tsv_row(e):
    return "\t".join([
        e["path"],
        e["name"],
        e.get("arch") or "",
        e.get("quant") or "",
        "%.1f" % (e.get("bytes", 0) / 1e9),
        str(e["layers"]) if e.get("layers") else "",
        str(e["ctx_len"]) if e.get("ctx_len") else "",
        e.get("alias") or "",
    ])


def resolve_selection(sel, entries):
    """Map a user selection to one discovered model entry.

    sel is one of:
      - a 1-based number from the discovered menu
      - a case-insensitive substring of path / display name / alias; if it
        matches several quantizations of the *same* model (same alias base),
        the largest file wins (best quantization); otherwise it is ambiguous
      - an existing file path outside MODEL_DIR (matched against entries or
        used as-is)

    Returns the entry dict, or raises ValueError with a helpful message.
    """
    n = len(entries)
    if n == 0:
        raise ValueError("no models discovered")
    if sel.isdigit() and int(sel) >= 1 and int(sel) <= n:
        return entries[int(sel) - 1]

    lsel = sel.lower()
    matches = []
    for e in entries:
        hay = ("%s\t%s\t%s" % (e["path"], e["name"], e.get("alias") or "")).lower()
        if lsel in hay:
            matches.append(e)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        bases = { (m.get("alias") or "").split(",")[0] for m in matches }
        if len(bases) == 1:
            # same model in several quantizations: largest file wins
            return max(matches, key=lambda m: m.get("bytes", 0))
        lines = ["ambiguous selection %r matches:" % sel]
        for i, e in enumerate(entries, 1):
            if e in matches:
                lines.append("  %d) %s [%s, %s GB]" % (
                    i, e["name"], e.get("quant") or "?",
                    "%.1f" % (e.get("bytes", 0) / 1e9)))
        raise ValueError("\n".join(lines))

    if sel.isdigit():
        raise ValueError("model number %s out of range (1-%d)" % (sel, n))
    # Allow an explicit GGUF path outside (or inside) the discovered list.
    if os.path.isfile(sel):
        e = _info_safe(sel)
        e["shard_count"] = 1
        return e
    raise ValueError("no model matching %r in discovered list" % sel)


def _menu_line(i, e):
    parts = ["%d) %s" % (i, e["name"])]
    if e.get("quant"):
        parts.append("[%s]" % e["quant"])
    parts.append("%.1f GB" % (e.get("bytes", 0) / 1e9))
    if e.get("layers"):
        parts.append("%s blocks" % e["layers"])
    if e.get("ctx_len"):
        parts.append("ctx<=%d" % e["ctx_len"])
    return "  " + "  ".join(parts)


def main():
    ap = argparse.ArgumentParser(description="GGUF header metadata reader")
    ap.add_argument("files", nargs="*", help="GGUF file paths")
    ap.add_argument("--all", action="store_true",
                    help="scan a directory (positional arg) for models")
    ap.add_argument("--tsv", action="store_true", help="TSV output (with --all)")
    ap.add_argument("--row", type=int, default=None,
                    help="with --all --tsv: print only this 1-based row")
    ap.add_argument("--depth", type=int, default=3,
                    help="directory scan depth (default 3)")
    ap.add_argument("--resolve", metavar="SEL", default=None,
                    help="with --all: resolve SEL (number/substring) to one "
                         "model; prints its TSV row, lists the menu on "
                         "no-match/ambiguity (stderr), exit 1")
    ap.add_argument("--sh-eval", action="store_true",
                    help="single-file mode: print shell-eval'able GGUF_* vars")
    ap.add_argument("--caps", action="store_true",
                    help="single-file mode: print capability tokens detected "
                         "from tensor directories (e.g. 'mtp'); scans all "
                         "shards of a split model")
    ap.add_argument("--menu", action="store_true",
                    help="with --all: print the numbered menu (same format "
                         "start_server.sh shows)")
    args = ap.parse_args()

    if args.all:
        if len(args.files) < 1:
            ap.error("--all requires at least one directory argument")
        for root in args.files:
            if not os.path.isdir(root):
                print("[!] not a directory: %s" % root, file=sys.stderr)
                return 1
        entries = scan_dirs(args.files, depth=args.depth)
        if not entries:
            print("[!] no .gguf files found under %s"
                  % " ".join(args.files), file=sys.stderr)
            return 1
        if args.resolve is not None:
            try:
                chosen = resolve_selection(args.resolve, entries)
            except ValueError as exc:
                print("[!] %s" % exc, file=sys.stderr)
                print("[!] Available models in %s:"
                      % " ".join(args.files), file=sys.stderr)
                for i, e in enumerate(entries, 1):
                    print(_menu_line(i, e), file=sys.stderr)
                return 1
            print(_tsv_row(chosen))
            return 0
        if args.menu:
            print("Models discovered in %s:" % " ".join(args.files))
            for i, e in enumerate(entries, 1):
                print(_menu_line(i, e))
            return 0
        if args.tsv:
            for i, e in enumerate(entries, 1):
                if args.row is not None and i != args.row:
                    continue
                print(_tsv_row(e))
            return 0
        print(json.dumps(entries, indent=2))
        return 0

    if args.caps:
        if len(args.files) != 1:
            ap.error("--caps requires exactly one file argument")
        print(" ".join(detect_caps(args.files[0])))
        return 0

    if args.sh_eval:
        if len(args.files) != 1:
            ap.error("--sh-eval requires exactly one file argument")
        info = model_info(args.files[0])  # raises on bad file -> traceback exit
        def _q(v):
            return "" if v is None else str(v)
        print("GGUF_NAME='%s'" % info["name"].replace("'", ""))
        print("GGUF_ARCH='%s'" % info["arch"])
        print("GGUF_QUANT='%s'" % _q(info.get("quant")))
        print("GGUF_SIZE_GB='%.1f'" % (info["bytes"] / 1e9))
        print("GGUF_LAYERS='%s'" % _q(info.get("layers")))
        print("GGUF_CTX='%s'" % _q(info.get("ctx_len")))
        print("GGUF_ALIAS='%s'" % info["alias"].replace("'", ""))
        return 0

    if not args.files:
        ap.error("provide GGUF file paths, or --all DIR")
    out = []
    for path in args.files:
        try:
            out.append(model_info(path))
        except Exception as exc:
            out.append({"path": path, "error": str(exc)})
    if len(out) == 1:
        print(json.dumps(out[0], indent=2))
    else:
        print(json.dumps(out, indent=2))
    return 0 if all("error" not in o for o in out) else 1


if __name__ == "__main__":
    sys.exit(main())