#!/usr/bin/env python3
# scripts/yconf.py
# ==============================================================================
# YAML config bridge: reads configs/settings.yaml + configs/models.yaml and
# serves them to bash scripts (shell-eval assignments / line output) and to
# Python callers (--json). Single source of truth for:
#   - server host/port/alias/flags, VRAM policy, speed-mode profiles
#   - benchmark / gpu-fit-test defaults
#   - model behaviour registry (default ctx, vision, DFlash) + download recipes
#
# Usage:
#   yconf.py get <dotted.path> [--file settings|models]
#   yconf.py shell settings                       # eval-able YCONF_* assignments
#   yconf.py shell speed-profile --name NAME     # YCONF_PROFILE_* assignments
#   yconf.py speed-args --name NAME              # spec args, one per line,
#                                                #   env overrides applied
#   yconf.py model-config --path P --name N --alias A   # YCONF_MC_* assignments
#   yconf.py download-menu                       # numbered download menu
#   yconf.py download-id --index N               # menu index -> download id
#   yconf.py download-files --id ID              # "repo<TAB>file" lines
#                                                #   (bundles expanded)
#   yconf.py validate                            # sanity-check both YAML files
#
# Precedence everywhere: env vars (LLM_*/BENCH_*) -> YAML -> script defaults.
# ==============================================================================
import argparse
import json
import os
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

def shell_settings():
    s = load_settings()
    server = _dig(s, "server")
    defaults = _dig(s, "defaults")
    vram = _dig(s, "vram")
    vision = _dig(s, "vision")
    bench = _dig(s, "bench")
    lines = [
        "YCONF_SV_HOST=%s" % _q(server["host"]),
        "YCONF_SV_PORT=%s" % _q(server["port"]),
        "YCONF_SV_ALIAS_SUFFIX=%s" % _q(server["alias_suffix"]),
        "YCONF_SV_ALWAYS_FLAGS=%s" % _q(" ".join(server["always_flags"])),
        "YCONF_DEF_CTX_TOKENS=%s" % _q(defaults["ctx_tokens"]),
        "YCONF_DEF_SPEED_MODE=%s" % _q(defaults["speed_mode"]),
        "YCONF_VRAM_DEFAULT_TARGET_GB=%s" % _q(vram["default_target_gb"]),
        "YCONF_VRAM_KV_RESERVE_GB=%s" % _q(vram["kv_reserve_gb"]),
        "YCONF_VRAM_CPU_ONLY_MAX_TARGET_GB=%s" % _q(vram["cpu_only_max_target_gb"]),
        "YCONF_VRAM_AUTOFIT_MIN_TARGET_GB=%s" % _q(vram["autofit_min_target_gb"]),
        "YCONF_VRAM_NOTE_CTX_TOKENS=%s" % _q(vram["note_ctx_tokens"]),
        "YCONF_VRAM_SLOTS_DEFAULT=%s" % _q(vram["slots_default"]),
        "YCONF_VRAM_WAIT_FREE_MIB=%s" % _q(vram["wait_free_mib"]),
        "YCONF_VRAM_WAIT_TIMEOUT_S=%s" % _q(vram["wait_timeout_s"]),
        "YCONF_VRAM_GPU_LABEL=%s" % _q(vram["gpu_label"]),
        "YCONF_VRAM_SYSTEM_RAM_GB=%s" % _q(vram["system_ram_gb"]),
        "YCONF_VISION_ENABLED_BY_DEFAULT=%s" % (
            "1" if vision["enabled_by_default"] else "0"),
        "YCONF_VISION_MMPROJ_PREFS=%s" % _q(" ".join(vision["mmproj_prefs"])),
        "YCONF_VISION_MMPROJ_GLOB=%s" % _q(vision["mmproj_glob"]),
        "YCONF_VISION_DFLASH_GLOB=%s" % _q(vision["dflash_glob"]),
        "YCONF_BENCH_PORT=%s" % _q(bench["port"]),
        "YCONF_BENCH_CTX=%s" % _q(bench["ctx"]),
        "YCONF_BENCH_NGL=%s" % _q(bench["ngl"]),
        "YCONF_BENCH_KV=%s" % _q(bench["kv"]),
        "YCONF_BENCH_MODES=%s" % _q(bench["modes"]),
        "YCONF_BENCH_LOAD_TIMEOUT_S=%s" % _q(bench["load_timeout_s"]),
        "YCONF_BENCH_VRAM_WAIT_S=%s" % _q(bench["vram_wait_s"]),
    ]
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

def _match_model(models_cfg, path, name, alias):
    """First registry entry whose `match` substrings hit path/name/alias."""
    hay = ("%s\t%s\t%s" % (path or "", name or "", alias or "")).lower()
    entries = models_cfg.get("models") or []
    for entry in entries:
        for pattern in entry.get("match") or []:
            if str(pattern).lower() in hay:
                return entry
    return None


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
    if entry is not None:
        if "vision_shared_dir" in entry:
            vision_shared = bool(entry["vision_shared_dir"])
        if "dflash" in entry:
            dflash = bool(entry["dflash"])
        ctx_note = entry.get("ctx_note", "")

    return "\n".join([
        "YCONF_MC_ID=%s" % _q(entry.get("id", "") if entry else ""),
        "YCONF_MC_CTX_SET=%s" % _q(ctx_set),
        "YCONF_MC_CTX_DEFAULT=%s" % _q(ctx),
        "YCONF_MC_CTX_NOTE=%s" % _q(ctx_note),
        "YCONF_MC_VISION_SHARED=%s" % ("1" if vision_shared else "0"),
        "YCONF_MC_DFLASH=%s" % ("1" if dflash else "0"),
        "YCONF_MC_DFLASH_HINT=%s" % _q(
            (entry or {}).get("dflash_hint", "") if entry else ""),
    ])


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


def _expand_files(by_id, download_id, seen=None):
    """Recursively expand bundles; returns [(repo, file), ...] in order."""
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
            files.extend(_expand_files(by_id, child, seen))
        return files
    repo = entry.get("repo")
    files = entry.get("files") or []
    if not repo or not files:
        raise ConfigError("download '%s' needs 'repo' and 'files'" % download_id)
    return [(repo, f) for f in files]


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
    _, by_id = _downloads(load_models())
    return "\n".join("%s\t%s" % (repo, f)
                     for repo, f in _expand_files(by_id, download_id_))


# ---- validation ---------------------------------------------------------------

def validate():
    errors = []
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
                    "speed_profiles", "bench"):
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

    by_id = {}
    if models_cfg is not None:
        if "downloads" in models_cfg:
            try:
                _, by_id = _downloads(models_cfg)
            except ConfigError as exc:
                errors.append("models.yaml: %s" % exc)
        for entry in models_cfg.get("models") or []:
            if "id" not in entry or not entry.get("match"):
                errors.append("models.yaml: model entry needs 'id' and 'match': %r"
                              % (entry.get("id", entry),))
        # Bundles must reference existing ids.
        for entry in (models_cfg.get("downloads") or []):
            for child in entry.get("includes") or []:
                if child not in by_id:
                    errors.append("models.yaml: bundle '%s' includes unknown id '%s'"
                                  % (entry.get("id"), child))

    if errors:
        for err in errors:
            sys.stderr.write("[!] %s\n" % err)
        return 1
    print("OK: settings.yaml + models.yaml valid "
          "(%d model profiles, %d download recipes)"
          % (len((models_cfg or {}).get("models") or []), len(by_id)))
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
                print(json.dumps({
                    "id": entry.get("id") if entry else None,
                    "matched": entry is not None,
                    "ctx_default": (entry or {}).get(
                        "default_ctx", defaults.get("ctx_tokens")),
                    "ctx_note": (entry or {}).get("ctx_note", ""),
                    "vision_shared_dir": bool((entry or {}).get(
                        "vision_shared_dir", defaults.get("vision_shared_dir", False))),
                    "dflash": bool((entry or {}).get(
                        "dflash", defaults.get("dflash", False))),
                }, indent=2))
            else:
                print(model_config(args.path, args.name, args.alias))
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