#!/usr/bin/env python3
# scripts/yconf.py
# ==============================================================================
# YAML config bridge: reads configs/settings.yaml + configs/models.yaml and
# serves them to bash scripts (shell-eval assignments / line output) and to
# Python callers (--json). Single source of truth for:
#   - server host/port/alias/flags, VRAM policy, speed-mode profiles,
#     on-disk paths (paths:), benchmark / eval defaults
#   - model-dependent registry (alias, default ctx, speed default, VRAM
#     target, vision/DFlash, eval tokenizer, per-model dir:/search_dirs)
#     + download recipes (dest_dir / linked model dir)
#
# Usage:
#   yconf.py get <dotted.path> [--file settings|models]
#   yconf.py shell settings                       # eval-able YCONF_* assignments
#   yconf.py shell speed-profile --name NAME     # YCONF_PROFILE_* assignments
#   yconf.py speed-args --name NAME              # spec args, one per line,
#                                                #   env overrides applied
#   yconf.py model-config --path P --name N --alias A   # YCONF_MC_* assignments
#                                                #   (--json for structured output)
#   yconf.py search-dirs                         # extra model dirs (models.yaml)
#   yconf.py models-list                         # id/match/alias registry table
#   yconf.py tokenizer-for --path P [--name N] [--alias A]
#                                                # "repo<TAB>include<TAB>local"
#                                                #   eval pairing for a served
#                                                #   model (empty = no registry
#                                                #   entry; caller fails loudly)
#   yconf.py download-menu                       # numbered download menu
#   yconf.py download-id --index N               # menu index -> download id
#   yconf.py download-files --id ID              # "repo<TAB>file<TAB>dest" lines
#                                                #   (bundles expanded; dest "" =
#                                                #   MODEL_DIR)
#   yconf.py validate                            # sanity-check both YAML files
#
# Precedence everywhere: env vars (LLM_*/BENCH_*) -> YAML -> script defaults.
# ==============================================================================
import argparse
import json
import os
import re
import shlex
import sys

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.stderr.write(
        "[!] yconf.py requires PyYAML: python3 -m pip install --user pyyaml\n")
    sys.exit(1)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(REPO_ROOT, "configs", "settings.yaml")
MODELS_PATH = os.path.join(REPO_ROOT, "configs", "models.yaml")

# spec-flag -> env var overrides (keep LLM_* compatibility from start_server.sh)
SPEC_ENV_OVERRIDES = {
    "--spec-draft-n-max": "LLM_MTP_DRAFTS",
    "--ubatch-size": "LLM_MTP_UBATCH",
    "--batch-size": "LLM_MTP_BATCH",
    "--spec-draft-n-ubatch": "LLM_MTP_DRAFT_UBATCH",
    "--spec-ngram-mod-n-max": "LLM_NGRAM_NMAX",
    "--spec-ngram-mod-n-min": "LLM_NGRAM_NMIN",
    "--spec-ngram-mod-n-match": "LLM_NGRAM_NMATCH",
}


class ConfigError(Exception):
    pass


def _load(path, label):
    if not os.path.isfile(path):
        raise ConfigError("missing %s config file: %s" % (label, path))
    with open(path, "r") as handle:
        try:
            data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ConfigError("%s config parse error in %s: %s"
                              % (label, path, exc))
    if not isinstance(data, dict):
        raise ConfigError("%s config %s must be a mapping" % (label, path))
    return data


def load_settings():
    return _load(SETTINGS_PATH, "settings")


def load_models():
    return _load(MODELS_PATH, "models")


def _dig(data, dotted):
    """Look up 'a.b.c'; raises ConfigError with the failing key."""
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError("unknown config key: %s" % dotted)
        node = node[part]
    return node


def _q(value):
    return shlex.quote(str(value))


# ---- shell settings -----------------------------------------------------------

# Top-level sections served by `shell settings`, mapped to their YCONF_*
# variable prefix. Sections missing from this map are NOT emitted
# (speed_profiles is served via `shell speed-profile` / `speed-args`).
# Adding a key to a listed section needs NO code change here — the emitter
# walks every leaf and emits YCONF_<PREFIX>_<KEY>.
_SHELL_PREFIXES = {
    "server": "SV",
    "defaults": "DEF",
    "paths": "PATHS",
    "vram": "VRAM",
    "vision": "VISION",
    "bench": "BENCH",
    "eval": "EVAL",
}


def _shell_scalar(value):
    """Render one YAML leaf as a shell-safe scalar string.

    Booleans -> 1/0; lists -> space-joined (consumers `read -ra` them);
    everything else -> str(). Nested mappings inside a served section are
    rejected by the caller (use a dedicated subcommand for those).
    """
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def shell_settings():
    s = load_settings()
    lines = []
    for section, prefix in _SHELL_PREFIXES.items():
        node = s.get(section)
        if node is None:
            continue  # validate() reports missing required sections
        if not isinstance(node, dict):
            raise ConfigError("settings.yaml: section '%s' must be a mapping"
                              % section)
        for key, value in node.items():
            if isinstance(value, dict):
                raise ConfigError(
                    "settings.yaml: unexpected nesting at %s.%s — sections "
                    "served by 'shell settings' must hold scalars/lists only"
                    % (section, key))
            var = "YCONF_%s_%s" % (
                prefix,
                re.sub(r"[^A-Za-z0-9]", "_", str(key)).upper(),
            )
            lines.append("%s=%s" % (var, _q(_shell_scalar(value))))
    return "\n".join(lines)


# ---- speed profiles -----------------------------------------------------------

def _profile(settings, name):
    profiles = _dig(settings, "speed_profiles")
    if name not in profiles:
        raise ConfigError("unknown speed profile '%s' (have: %s)"
                          % (name, ", ".join(sorted(profiles))))
    profile = profiles[name]
    for key in ("kv", "log", "spec_args"):
        if key not in profile:
            raise ConfigError("speed profile '%s' missing key '%s'" % (name, key))
    return profile


def shell_speed_profile(name):
    profile = _profile(load_settings(), name)
    return "\n".join([
        "YCONF_PROFILE_KV=%s" % _q(profile["kv"]),
        "YCONF_PROFILE_LOG=%s" % _q(profile["log"]),
        "YCONF_PROFILE_BATCH_SAMPLING=%s" % (
            "1" if profile.get("batch_sampling") else "0"),
        "YCONF_PROFILE_DESCRIPTION=%s" % _q(profile.get("description", "")),
    ])


def speed_args(name):
    """Spec args one per line; LLM_* env overrides replace flag values."""
    profile = _profile(load_settings(), name)
    out = []
    for entry in profile["spec_args"]:
        parts = str(entry).split(None, 1)
        flag = parts[0]
        value = parts[1] if len(parts) > 1 else None
        env_key = SPEC_ENV_OVERRIDES.get(flag)
        if env_key and os.environ.get(env_key):
            value = os.environ[env_key]
        out.append(flag if value is None else "%s %s" % (flag, value))
    return "\n".join(out)


# ---- model registry -----------------------------------------------------------

def match_model(models_cfg, path, name, alias):
    """First registry entry whose `match` substrings hit path/name/alias.

    Public: scripts/gguf_info.py uses this (when PyYAML is available) so the
    registry `alias:` field is the single source of truth for server aliases,
    with the gguf_info built-ins as a no-YAML fallback.
    """
    hay = ("%s\t%s\t%s" % (path or "", name or "", alias or "")).lower()
    entries = models_cfg.get("models") or []
    for entry in entries:
        for pattern in entry.get("match") or []:
            if str(pattern).lower() in hay:
                return entry
    return None


def _match_model(models_cfg, path, name, alias):
    return match_model(models_cfg, path, name, alias)


def registry_entry(path, name, alias=""):
    """Convenience: load models.yaml and return the matching entry (or None)."""
    return match_model(load_models(), path, name, alias)


def _entry_field(entry, defaults, key):
    """Resolve a per-model field: entry -> models.yaml defaults -> ''."""
    if entry is not None and key in entry and entry[key] not in (None, ""):
        return entry[key]
    val = defaults.get(key)
    return "" if val is None else val


def _tokenizer_fields(entry):
    tok = (entry or {}).get("tokenizer") or {}
    if not isinstance(tok, dict):
        raise ConfigError("model entry '%s': tokenizer must be a mapping"
                          % (entry or {}).get("id", "?"))
    return (tok.get("repo", ""), tok.get("include", ""), tok.get("local", ""))


def model_config(path, name, alias):
    models_cfg = load_models()
    settings = load_settings()
    defaults = models_cfg.get("defaults") or {}
    entry = _match_model(models_cfg, path, name, alias)

    # ctx_set=1 means the registry supplies a default ctx that start_server.sh
    # applies when the user leaves the prompt blank. An entry WITHOUT
    # default_ctx (e.g. muse-glimmer) keeps ctx_set=0 so the VRAM calculator
    # decides — preserving the historical behaviour for unregistered models.
    if entry is not None and "default_ctx" in entry:
        ctx = entry["default_ctx"]
        ctx_set = 1
    else:
        ctx = defaults.get("ctx_tokens", _dig(settings, "defaults.ctx_tokens"))
        ctx_set = 0

    vision_shared = defaults.get("vision_shared_dir", False)
    dflash = defaults.get("dflash", False)
    ctx_note = ""
    mmproj_prefs = ""
    if entry is not None:
        if "vision_shared_dir" in entry:
            vision_shared = bool(entry["vision_shared_dir"])
        if "dflash" in entry:
            dflash = bool(entry["dflash"])
        ctx_note = entry.get("ctx_note", "")
        if entry.get("mmproj_prefs"):
            mmproj_prefs = " ".join(str(p) for p in entry["mmproj_prefs"])

    # Per-model speed-mode / VRAM-target defaults (model-dependent policy).
    # Empty string = fall through to settings.yaml in the calling script.
    speed_mode = _entry_field(entry, defaults, "default_speed")
    vram_target = _entry_field(entry, defaults, "vram_target_gb")
    tok_repo, tok_include, tok_local = _tokenizer_fields(entry)

    # Per-model canonical on-disk directory (e.g. an SSD mount for a hot
    # model). Empty = the model lives under MODEL_DIR like everything else.
    model_dir = ""
    if entry is not None and entry.get("dir"):
        model_dir = os.path.expanduser(str(entry["dir"]))

    return "\n".join([
        "YCONF_MC_ID=%s" % _q(entry.get("id", "") if entry else ""),
        "YCONF_MC_CTX_SET=%s" % _q(ctx_set),
        "YCONF_MC_CTX_DEFAULT=%s" % _q(ctx),
        "YCONF_MC_CTX_NOTE=%s" % _q(ctx_note),
        "YCONF_MC_VISION_SHARED=%s" % ("1" if vision_shared else "0"),
        "YCONF_MC_MMPROJ_PREFS=%s" % _q(mmproj_prefs),
        "YCONF_MC_DFLASH=%s" % ("1" if dflash else "0"),
        "YCONF_MC_DFLASH_HINT=%s" % _q(
            (entry or {}).get("dflash_hint", "") if entry else ""),
        "YCONF_MC_SPEED_MODE=%s" % _q(speed_mode),
        "YCONF_MC_VRAM_TARGET_GB=%s" % _q(vram_target),
        "YCONF_MC_DIR=%s" % _q(model_dir),
        "YCONF_MC_TOK_REPO=%s" % _q(tok_repo),
        "YCONF_MC_TOK_INCLUDE=%s" % _q(tok_include),
        "YCONF_MC_TOK_LOCAL=%s" % _q(tok_local),
    ])


def search_dirs():
    """All registry-declared model directories (expanduser'd, deduped).

    Each entry's canonical `dir:` plus its extra `search_dirs:` — scripts/
    start_server.sh, list_models.sh and the benchmark scripts scan MODEL_DIR
    plus these roots, so models can live on different disks (SSD for hot
    models, HDD for bulk) purely via configs/models.yaml.
    """
    models_cfg = load_models()
    seen = []
    for entry in models_cfg.get("models") or []:
        declared = []
        if entry.get("dir"):
            declared.append(str(entry["dir"]))
        declared.extend(entry.get("search_dirs") or [])
        for d in declared:
            d = os.path.expanduser(str(d))
            if d not in seen:
                seen.append(d)
    return "\n".join(seen)


def models_list():
    """Registry overview: id <TAB> match <TAB> alias (one line per entry)."""
    models_cfg = load_models()
    lines = []
    for entry in models_cfg.get("models") or []:
        lines.append("%s\t%s\t%s" % (
            entry.get("id", "?"),
            ",".join(str(p) for p in entry.get("match") or []),
            entry.get("alias", ""),
        ))
    return "\n".join(lines)


def tokenizer_for(path="", name="", alias=""):
    """Resolve the eval tokenizer pairing for a served model.

    Prints ``repo<TAB>include<TAB>local`` (empty fields where the registry
    entry omits them) for the FIRST registry entry whose match substrings hit
    path/name/alias — the same matcher the launcher uses, so the served
    model's GGUF path is the reliable key (the server alias may be a
    machine-wide suffix like 'coder-primary' that matches nothing).
    scripts/eval/quality/eval_quality.sh uses this instead of a hardcoded
    Qwen4 path (G1): a model with no registry tokenizer pairing gets empty
    fields and the wrapper fails loudly rather than silently tokenizing with
    the wrong tokenizer.
    """
    entry = match_model(load_models(), path, name, alias)
    repo, include, local = _tokenizer_fields(entry)
    return "%s\t%s\t%s" % (repo, include, local)


# ---- downloads ----------------------------------------------------------------

def _downloads(models_cfg):
    entries = models_cfg.get("downloads") or []
    by_id = {}
    for entry in entries:
        if "id" not in entry:
            raise ConfigError("downloads entry without 'id': %r" % (entry,))
        if entry["id"] in by_id:
            raise ConfigError("duplicate download id: %s" % entry["id"])
        by_id[entry["id"]] = entry
    return entries, by_id


def _expand_files(by_id, models_by_id, download_id, seen=None):
    """Recursively expand bundles; returns [(repo, file, dest), ...] in order.

    `dest` is where the file downloads to: the recipe's optional `dest_dir`,
    else the canonical `dir:` of the model linked via the recipe's optional
    `model:` field, else "" (= MODEL_DIR, the default).
    """
    seen = seen or set()
    if download_id in seen:
        raise ConfigError("circular bundle reference: %s" % download_id)
    seen.add(download_id)
    if download_id not in by_id:
        raise ConfigError("unknown download id: %s" % download_id)
    entry = by_id[download_id]
    if "includes" in entry:
        files = []
        for child in entry["includes"]:
            files.extend(_expand_files(by_id, models_by_id, child, seen))
        return files
    repo = entry.get("repo")
    files = entry.get("files") or []
    dest = entry.get("dest_dir") or ""
    if not dest and entry.get("model"):
        linked = models_by_id.get(entry["model"])
        if linked is not None and linked.get("dir"):
            dest = str(linked["dir"])
    dest = os.path.expanduser(dest) if dest else ""
    if not repo or not files:
        raise ConfigError("download '%s' needs 'repo' and 'files'" % download_id)
    return [(repo, f, dest) for f in files]


def download_menu():
    entries, _ = _downloads(load_models())
    lines = []
    for index, entry in enumerate(entries, 1):
        lines.append("%d) [%s] %s" % (index, entry["id"], entry.get("label", "")))
    return "\n".join(lines)


def download_id(index):
    entries, _ = _downloads(load_models())
    if not 1 <= index <= len(entries):
        raise ConfigError("menu index %d out of range 1-%d" % (index, len(entries)))
    return entries[index - 1]["id"]


def download_files(download_id_):
    models_cfg = load_models()
    _, by_id = _downloads(models_cfg)
    models_by_id = {e.get("id"): e for e in (models_cfg.get("models") or [])
                    if e.get("id")}
    return "\n".join("%s\t%s\t%s" % (repo, f, dest or "")
                     for repo, f, dest
                     in _expand_files(by_id, models_by_id, download_id_))


# ---- validation ---------------------------------------------------------------

def validate():
    errors = []
    warnings = []
    try:
        settings = load_settings()
    except ConfigError as exc:
        errors.append(str(exc))
        settings = None
    try:
        models_cfg = load_models()
    except ConfigError as exc:
        errors.append(str(exc))
        models_cfg = None

    if settings is not None:
        for key in ("server", "defaults", "vram", "vision",
                    "speed_profiles", "bench", "eval"):
            if key not in settings:
                errors.append("settings.yaml: missing top-level '%s'" % key)
        profiles = settings.get("speed_profiles") or {}
        for name in ("baseline", "ngram", "maxspeed"):
            if name not in profiles:
                errors.append("settings.yaml: missing speed profile '%s'" % name)
        for name, profile in profiles.items():
            for key in ("kv", "log", "spec_args"):
                if key not in profile:
                    errors.append("settings.yaml: profile '%s' missing '%s'"
                                  % (name, key))
        # eval section type checks (consumed as ints by the wrappers).
        ev = settings.get("eval") or {}
        for key in ("port", "concurrency", "timeout", "max_length"):
            if key in ev and not isinstance(ev[key], int):
                errors.append("settings.yaml: eval.%s must be an integer" % key)
        # Sanity: max_length must leave room for the biggest task gen
        # budget the repo's task overrides use (aime25: 32768).
        if isinstance(ev.get("max_length"), int) and ev["max_length"] <= 32768:
            warnings.append(
                "settings.yaml: eval.max_length=%d leaves no room for "
                "aime25's 32768-token generation budget" % ev["max_length"])
        # paths: is optional (env.sh falls back to built-in defaults when
        # absent); when present it must map names to strings.
        paths = settings.get("paths")
        if paths is not None:
            if not isinstance(paths, dict):
                errors.append("settings.yaml: 'paths' must be a mapping")
            else:
                for pkey, pval in paths.items():
                    if not isinstance(pval, str):
                        errors.append("settings.yaml: paths.%s must be a string"
                                      % pkey)

    by_id = {}
    if models_cfg is not None:
        if "downloads" in models_cfg:
            try:
                _, by_id = _downloads(models_cfg)
            except ConfigError as exc:
                errors.append("models.yaml: %s" % exc)
        profile_names = set(((settings or {}).get("speed_profiles") or {}).keys())
        seen_ids = set()
        entries = models_cfg.get("models") or []
        for entry in entries:
            eid = entry.get("id")
            label = "model entry '%s'" % (eid or entry)
            if not eid or not entry.get("match"):
                errors.append("models.yaml: %s needs 'id' and 'match': %r"
                              % (label, entry))
                continue
            if eid in seen_ids:
                errors.append("models.yaml: duplicate model id '%s'" % eid)
            seen_ids.add(eid)
            if not isinstance(entry.get("match"), list) or not all(
                    isinstance(p, str) for p in entry["match"]):
                errors.append("models.yaml: %s 'match' must be a list of strings"
                              % label)
            for key in ("alias", "ctx_note", "dflash_hint"):
                if key in entry and not isinstance(entry[key], str):
                    errors.append("models.yaml: %s '%s' must be a string"
                                  % (label, key))
            for key in ("default_ctx", "vram_target_gb"):
                if key in entry and not isinstance(entry[key], int):
                    errors.append("models.yaml: %s '%s' must be an integer"
                                  % (label, key))
            if "default_speed" in entry:
                if profile_names and entry["default_speed"] not in profile_names:
                    errors.append(
                        "models.yaml: %s default_speed '%s' is not a speed "
                        "profile in settings.yaml (have: %s)"
                        % (label, entry["default_speed"],
                           ", ".join(sorted(profile_names))))
            if "search_dirs" in entry:
                if not isinstance(entry["search_dirs"], list) or not all(
                        isinstance(d, str) for d in entry["search_dirs"]):
                    errors.append("models.yaml: %s 'search_dirs' must be a list "
                                  "of strings" % label)
            if "dir" in entry:
                if not isinstance(entry["dir"], str):
                    errors.append("models.yaml: %s 'dir' must be a string" % label)
                elif not (entry["dir"].startswith("/")
                          or entry["dir"].startswith("~")):
                    warnings.append(
                        "models.yaml: %s 'dir' is neither absolute nor "
                        "~-rooted: '%s' (discovery may not find it)"
                        % (label, entry["dir"]))
            if "tokenizer" in entry:
                tok = entry["tokenizer"]
                if not isinstance(tok, dict) or not all(
                        isinstance(tok.get(k, ""), str)
                        for k in ("repo", "include", "local")):
                    errors.append("models.yaml: %s 'tokenizer' must be a mapping "
                                  "with string repo/include/local" % label)
            # Match-pattern shadowing: first match wins, so an earlier entry's
            # pattern that is a substring of a later entry's pattern silently
            # steals its files.
            for other in entries:
                if other is entry:
                    continue
                for p1 in entry.get("match") or []:
                    for p2 in other.get("match") or []:
                        if str(p1) != str(p2) and str(p1).lower() in str(p2).lower():
                            warnings.append(
                                "models.yaml: '%s' matches earlier on '%s' — "
                                "files intended for '%s' (pattern '%s') may "
                                "match it first"
                                % (eid, p1, other.get("id"), p2))
                        elif str(p1) == str(p2):
                            warnings.append(
                                "models.yaml: duplicate match pattern '%s' on "
                                "'%s' and '%s'" % (p1, eid, other.get("id")))
        # Bundles must reference existing ids; `model:` links must resolve.
        for entry in (models_cfg.get("downloads") or []):
            for child in entry.get("includes") or []:
                if child not in by_id:
                    errors.append("models.yaml: bundle '%s' includes unknown id '%s'"
                                  % (entry.get("id"), child))
            if "model" in entry:
                if not isinstance(entry["model"], str):
                    errors.append("models.yaml: download '%s' 'model' must be "
                                  "a string" % entry.get("id"))
                elif entry["model"] not in seen_ids:
                    errors.append("models.yaml: download '%s' links unknown "
                                  "model id '%s'" % (entry.get("id"),
                                                     entry["model"]))
            if "dest_dir" in entry and not isinstance(entry["dest_dir"], str):
                errors.append("models.yaml: download '%s' dest_dir must be a string"
                              % entry.get("id"))

    for warn in warnings:
        sys.stderr.write("[!] yconf validate (warning): %s\n" % warn)
    if errors:
        for err in errors:
            sys.stderr.write("[!] %s\n" % err)
        return 1
    print("OK: settings.yaml + models.yaml valid "
          "(%d model profiles, %d download recipes%s)"
          % (len((models_cfg or {}).get("models") or []), len(by_id),
             ", %d warning(s)" % len(warnings) if warnings else ""))
    return 0


# ---- CLI ----------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="YAML config bridge for configs/settings.yaml + configs/models.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_get = sub.add_parser("get", help="print one scalar value")
    p_get.add_argument("dotted_path")
    p_get.add_argument("--file", choices=("settings", "models"),
                       default="settings")

    p_shell = sub.add_parser("shell", help="emit shell assignments")
    p_shell.add_argument("target", choices=("settings", "speed-profile"))
    p_shell.add_argument("--name", help="speed profile name")

    p_args = sub.add_parser("speed-args", help="spec args, one per line")
    p_args.add_argument("--name", required=True)

    p_mc = sub.add_parser("model-config", help="registry lookup for a model")
    p_mc.add_argument("--path", default="")
    p_mc.add_argument("--name", default="")
    p_mc.add_argument("--alias", default="")
    p_mc.add_argument("--json", action="store_true")

    sub.add_parser("search-dirs",
                   help="extra model directories declared in models.yaml")
    sub.add_parser("models-list",
                   help="registry overview: id <TAB> match <TAB> alias")

    p_tok = sub.add_parser("tokenizer-for",
                           help="eval tokenizer pairing for a served model")
    p_tok.add_argument("--path", default="")
    p_tok.add_argument("--name", default="")
    p_tok.add_argument("--alias", default="")

    p_menu = sub.add_parser("download-menu")
    p_id = sub.add_parser("download-id")
    p_id.add_argument("--index", type=int, required=True)
    p_files = sub.add_parser("download-files")
    p_files.add_argument("--id", required=True)

    sub.add_parser("validate")

    args = parser.parse_args(argv)
    try:
        if args.command == "get":
            data = (load_settings() if args.file == "settings" else load_models())
            value = _dig(data, args.dotted_path)
            if isinstance(value, (list, dict)):
                print(json.dumps(value))
            else:
                print(value)
        elif args.command == "shell":
            if args.target == "settings":
                print(shell_settings())
            else:
                if not args.name:
                    raise ConfigError("shell speed-profile needs --name")
                print(shell_speed_profile(args.name))
        elif args.command == "speed-args":
            print(speed_args(args.name))
        elif args.command == "model-config":
            if args.json:
                models_cfg = load_models()
                entry = _match_model(models_cfg, args.path, args.name, args.alias)
                defaults = models_cfg.get("defaults") or {}
                tok_repo, tok_include, tok_local = _tokenizer_fields(entry)
                entry_dir = (entry or {}).get("dir")
                print(json.dumps({
                    "id": entry.get("id") if entry else None,
                    "matched": entry is not None,
                    "dir": os.path.expanduser(str(entry_dir)) if entry_dir else "",
                    "ctx_default": (entry or {}).get(
                        "default_ctx", defaults.get("ctx_tokens")),
                    "ctx_note": (entry or {}).get("ctx_note", ""),
                    "vision_shared_dir": bool((entry or {}).get(
                        "vision_shared_dir", defaults.get("vision_shared_dir", False))),
                    "dflash": bool((entry or {}).get(
                        "dflash", defaults.get("dflash", False))),
                    "default_speed": _entry_field(entry, defaults, "default_speed"),
                    "vram_target_gb": _entry_field(entry, defaults, "vram_target_gb"),
                    "tokenizer": {"repo": tok_repo, "include": tok_include,
                                  "local": tok_local},
                }, indent=2))
            else:
                print(model_config(args.path, args.name, args.alias))
        elif args.command == "search-dirs":
            print(search_dirs())
        elif args.command == "models-list":
            print(models_list())
        elif args.command == "tokenizer-for":
            print(tokenizer_for(args.path, args.name, args.alias))
        elif args.command == "download-menu":
            print(download_menu())
        elif args.command == "download-id":
            print(download_id(args.index))
        elif args.command == "download-files":
            print(download_files(args.id))
        elif args.command == "validate":
            return validate()
    except ConfigError as exc:
        sys.stderr.write("[!] yconf: %s\n" % exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())