# tests/test_yconf.py
# Regression tests for the YAML config bridge (scripts/yconf.py) and the
# configs/settings.yaml + configs/models.yaml files it serves.
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import yconf  # noqa: E402


class ValidateTests(unittest.TestCase):
    def test_repo_configs_validate(self):
        # validate() prints/returns; capture via subprocess to keep stdout clean.
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "yconf.py"), "validate"],
            text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("OK", result.stdout)


class ShellSettingsTests(unittest.TestCase):
    def test_shell_settings_are_bash_evaluable(self):
        result = subprocess.run(
            ["bash", "-c",
             'eval "$(python3 "%s" shell settings)"; '
             'echo "$YCONF_SV_PORT $YCONF_SV_ALIAS_SUFFIX $YCONF_DEF_SPEED_MODE"'
             % (ROOT / "scripts" / "yconf.py")],
            text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        # Values come from configs/settings.yaml.
        self.assertEqual(result.stdout.split(), ["8080", "coder-primary", "maxspeed"])

    def test_every_settings_leaf_is_emitted(self):
        # Drift guard: the generic emitter must cover every leaf key of every
        # served section (speed_profiles is served by `shell speed-profile`).
        settings = yconf.load_settings()
        emitted = dict(
            line.split("=", 1) for line in yconf.shell_settings().splitlines()
        )
        expected_names = set()
        for section, prefix in yconf._SHELL_PREFIXES.items():
            node = settings.get(section) or {}
            for key, value in node.items():
                if isinstance(value, dict):
                    self.fail("settings.yaml: %s.%s must not nest" % (section, key))
                var = "YCONF_%s_%s" % (
                    prefix,
                    re.sub(r"[^A-Za-z0-9]", "_", str(key)).upper(),
                )
                self.assertIn(var, emitted,
                              "settings.yaml leaf %s.%s is not emitted" % (section, key))
                expected_names.add(var)
        # No emitted variable without a YAML leaf behind it (speed_profiles
        # excluded — it has its own subcommand).
        for var in emitted:
            self.assertIn(var, expected_names,
                          "emitted %s has no settings.yaml leaf" % var)

    def test_eval_section_is_emitted(self):
        out = yconf.shell_settings()
        self.assertIn("YCONF_EVAL_PORT=", out)
        self.assertIn("YCONF_EVAL_MAX_LENGTH=", out)
        # The Q1 fix depends on max_length exceeding aime25's 32k gen budget.
        self.assertGreater(int(out.split("YCONF_EVAL_MAX_LENGTH=")[1].split()[0]),
                           32768)

    def test_paths_section_is_emitted(self):
        # env.sh resolves MODEL_DIR / LLAMA_CPP_DIR / LOG_DIR / BIN_DIR from
        # these (precedence: env var -> config.env -> paths: -> built-in).
        out = yconf.shell_settings()
        for var in ("YCONF_PATHS_MODEL_DIR", "YCONF_PATHS_LLAMA_CPP_DIR",
                    "YCONF_PATHS_LOG_DIR", "YCONF_PATHS_BIN_DIR"):
            self.assertIn(var + "=", out)
        # Portable ~ values stay unexpanded here; scripts/env.sh expands them.
        self.assertIn("~/hdd/local-llm/downloads", out)


class SpeedProfileTests(unittest.TestCase):
    def test_maxspeed_profile_args(self):
        args = yconf.speed_args("maxspeed").splitlines()
        self.assertIn("--spec-type draft-mtp", args)
        self.assertIn("--spec-draft-n-max 2", args)
        self.assertIn("--ubatch-size 512", args)

    def test_env_overrides_replace_flag_values(self):
        old = os.environ.get("LLM_MTP_UBATCH")
        os.environ["LLM_MTP_UBATCH"] = "256"
        try:
            args = yconf.speed_args("maxspeed").splitlines()
            self.assertIn("--ubatch-size 256", args)
        finally:
            if old is None:
                del os.environ["LLM_MTP_UBATCH"]
            else:
                os.environ["LLM_MTP_UBATCH"] = old

    def test_unknown_profile_raises(self):
        with self.assertRaises(yconf.ConfigError):
            yconf.speed_args("nope")


class ModelRegistryTests(unittest.TestCase):
    def test_qwen4_matches_with_ctx_and_shared_vision(self):
        out = yconf.model_config(
            "/hdd/downloads/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "Qwen4-35B-A3B", "qwen4-35b-a3b,qwen4")
        self.assertIn("YCONF_MC_ID=qwen4-35b-a3b", out)
        self.assertIn("YCONF_MC_CTX_SET=1", out)
        self.assertIn("YCONF_MC_CTX_DEFAULT=262144", out)
        self.assertIn("YCONF_MC_VISION_SHARED=1", out)

    def test_unregistered_model_gets_fallbacks(self):
        out = yconf.model_config("/m/text.gguf", "text", "text")
        self.assertIn("YCONF_MC_ID=''", out)
        self.assertIn("YCONF_MC_CTX_SET=0", out)
        self.assertIn("YCONF_MC_VISION_SHARED=0", out)
        self.assertIn("YCONF_MC_DFLASH=0", out)

    def test_muse_glimmer_gets_dflash(self):
        out = yconf.model_config(
            "/hdd/downloads/Muse-Glimmer-1.5-30B-UD-Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
            "Muse-Glimmer-1.5-30B", "")
        self.assertIn("YCONF_MC_ID=muse-glimmer-30b", out)
        self.assertIn("YCONF_MC_DFLASH=1", out)
        # No default_ctx -> VRAM calculator decides (ctx_set stays 0).
        self.assertIn("YCONF_MC_CTX_SET=0", out)

    def test_per_model_speed_and_vram_defaults(self):
        # Model-dependent params (G2 reorg): registry entries carry their own
        # speed/VRAM defaults; unregistered models get empty strings so the
        # caller falls through to settings.yaml.
        out = yconf.model_config("/hdd/x/Qwen4-35B-A3B.gguf", "Qwen4-35B-A3B", "")
        self.assertIn("YCONF_MC_SPEED_MODE=maxspeed", out)
        self.assertIn("YCONF_MC_VRAM_TARGET_GB=24", out)
        out = yconf.model_config("/m/text.gguf", "text", "text")
        self.assertIn("YCONF_MC_SPEED_MODE=''", out)
        self.assertIn("YCONF_MC_VRAM_TARGET_GB=''", out)

    def test_qwen4_tokenizer_pairing(self):
        # G1: eval tokenizer comes from the registry, not a hardcoded path.
        out = yconf.model_config("/hdd/x/Qwen4-35B-A3B.gguf", "Qwen4-35B-A3B", "")
        self.assertIn("YCONF_MC_TOK_REPO=Qwen/Qwen4-35B-A3B", out)
        self.assertIn("tokenizer-compat", out)
        # Models without a tokenizer entry emit empty fields (eval_quality.sh
        # then fails loudly instead of silently using the wrong tokenizer).
        out = yconf.model_config("/m/text.gguf", "text", "text")
        self.assertIn("YCONF_MC_TOK_REPO=''", out)

    def test_search_dirs_and_models_list(self):
        # search-dirs/models-list must not crash and must be tab-separated.
        yconf.search_dirs()
        rows = yconf.models_list().splitlines()
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(len(row.split("\t")), 3)
        ids = {row.split("\t")[0] for row in rows}
        self.assertIn("qwen4-35b-a3b", ids)

    def test_model_dir_field_resolution(self):
        # Per-model canonical dir: (models.yaml `dir:`) is reported by
        # model-config as YCONF_MC_DIR. The reference registry leaves dir:
        # unset (everything under MODEL_DIR), so the field resolves empty.
        out = yconf.model_config("/hdd/x/Qwen4-35B-A3B.gguf", "Qwen4-35B-A3B", "")
        self.assertIn("YCONF_MC_DIR=''", out)
        out = yconf.model_config("/m/text.gguf", "text", "text")
        self.assertIn("YCONF_MC_DIR=''", out)

    def test_search_dirs_includes_model_dir(self):
        # A declared `dir:` joins the search roots ahead of `search_dirs:` —
        # this is how a hot model on an SSD is discovered without touching
        # MODEL_DIR. Exercised against a synthetic registry.
        original = yconf.load_models
        yconf.load_models = lambda: {"models": [
            {"id": "m1", "dir": "~/ssd/m1", "search_dirs": ["/extra/m1"]},
        ]}
        try:
            roots = yconf.search_dirs().splitlines()
        finally:
            yconf.load_models = original
        self.assertEqual(roots, [os.path.expanduser("~/ssd/m1"), "/extra/m1"])

    def test_tokenizer_for_served_model(self):
        # G1: eval tokenizer pairing resolves from the registry by GGUF path —
        # the served alias may be a machine-wide suffix ('coder-primary') that
        # matches no registry entry, so path is the reliable key.
        out = yconf.tokenizer_for(
            path="/hdd/downloads/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            name="Qwen4-35B-A3B", alias="coder-primary")
        repo, include, local = out.split("\t")
        self.assertEqual(repo, "Qwen/Qwen4-35B-A3B")
        self.assertIn("tokenizer-compat", include)
        self.assertTrue(local)
        # Unknown model -> all fields empty (eval_quality.sh fails loudly
        # instead of silently using another model's tokenizer).
        self.assertEqual(yconf.tokenizer_for(path="/x/other.gguf"), "\t\t")


class DownloadRecipeTests(unittest.TestCase):
    def test_bundle_expands_to_all_member_files(self):
        files = yconf.download_files("all").splitlines()
        repos_files = [line.split("\t") for line in files]
        # Bundle 'all' = 32B coder (1) + deepseek (1) + 1.5B (1) + qwen4 IQ4_XS (2 shards + mmproj).
        self.assertEqual(len(repos_files), 6)
        joined = "\n".join(files)
        self.assertIn("qwen2.5-coder-32b-instruct-q4_k_m.gguf", joined)
        self.assertIn("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", joined)
        self.assertIn("mmproj-F16.gguf", joined)

    def test_every_file_row_has_a_dest_field(self):
        # download-files emits repo<TAB>file<TAB>dest (dest "" = MODEL_DIR);
        # download_models.sh reads the third column.
        for line in yconf.download_files("all").splitlines():
            parts = line.split("\t")
            self.assertEqual(len(parts), 3, "missing dest column: %r" % line)

    def test_menu_indices_map_to_ids(self):
        first = yconf.download_id(1)
        self.assertEqual(first, "all")
        with self.assertRaises(yconf.ConfigError):
            yconf.download_id(99)

    def test_unknown_download_id_raises(self):
        with self.assertRaises(yconf.ConfigError):
            yconf.download_files("does-not-exist")

    def test_expand_files_model_link_dest(self):
        # Recipe-level `model: <id>` link: the download destination falls back
        # to the linked model's canonical `dir:` (an explicit `dest_dir` on
        # the recipe still wins; neither -> "" = MODEL_DIR).
        by_id = {
            "r1": {"id": "r1", "repo": "org/repo", "files": ["a.gguf"],
                   "model": "m1"},
            "r2": {"id": "r2", "repo": "org/repo", "files": ["b.gguf"],
                   "dest_dir": "/explicit", "model": "m1"},
            "r3": {"id": "r3", "repo": "org/repo", "files": ["c.gguf"]},
        }
        models_by_id = {"m1": {"id": "m1", "dir": "~/ssd/m1"}}
        self.assertEqual(
            yconf._expand_files(by_id, models_by_id, "r1"),
            [("org/repo", "a.gguf", os.path.expanduser("~/ssd/m1"))])
        self.assertEqual(
            yconf._expand_files(by_id, models_by_id, "r2"),
            [("org/repo", "b.gguf", "/explicit")])
        self.assertEqual(
            yconf._expand_files(by_id, models_by_id, "r3"),
            [("org/repo", "c.gguf", "")])


class TaskOverrideTests(unittest.TestCase):
    # scripts/eval/quality/tasks/ shadows packaged lm-eval task configs via
    # --include_path. These tests guard the Q1 fixes without needing lm_eval
    # installed (the full load path is exercised by the eval venv).
    TASKS_DIR = ROOT / "scripts" / "eval" / "quality" / "tasks"

    def _load(self, name):
        import yaml

        class _LenientLoader(yaml.SafeLoader):
            pass

        # lm-eval task YAMLs use !function tags; keep them as raw strings.
        _LenientLoader.add_multi_constructor(
            "!", lambda loader, suffix, node: (
                loader.construct_scalar(node)
                if isinstance(node, yaml.ScalarNode) else None))

        path = self.TASKS_DIR / name
        self.assertTrue(path.is_file(), "missing task override %s" % path)
        with path.open() as fh:
            return yaml.load(fh, Loader=_LenientLoader)

    def test_aime25_override_stops_are_qwen_safe(self):
        cfg = self._load("aime25.yaml")
        until = cfg["generation_kwargs"]["until"]
        # "##" killed thinking-model generations at the first markdown header
        # (AIME25 0/30, 2026-12-22 run); Llama-only tokens are inert noise.
        self.assertNotIn("##", until)
        self.assertNotIn("<|eot_id|>", until)
        self.assertNotIn("</s>", until)
        # Dataset/metric wiring must stay identical to the packaged task.
        self.assertEqual(cfg["task"], "aime25")
        self.assertEqual(cfg["dataset_path"], "math-ai/aime25")
        self.assertEqual(cfg["metric_list"][0]["metric"], "exact_match")
        self.assertEqual(cfg["generation_kwargs"]["max_gen_toks"], 32768)

    def test_aime25_override_prompt_has_qwen4_chat_structure(self):
        # Q1 fourth layer (2026-12-30): a bare "Question: X\nAnswer:" prompt
        # never puts Qwen4 into assistant/thinking format — the model
        # pattern-completes a stream of OTHER AIME problems (133 answers in
        # one 32k-token generation). The prompt must mimic the server's chat
        # rendering: reasoning-effort preamble + user turn + assistant marker
        # + the begin-of-thinking prefill (server tokenizes it as a real
        # special token — verified live).
        cfg = self._load("aime25.yaml")
        text = cfg["doc_to_text"]
        self.assertIn("Reasoning effort is set to high.", text)
        self.assertIn("{{problem}}", text)
        self.assertIn("assistant\n", text)
        self.assertIn("\x3cthink\x3e", text)
        # The end-of-thinking token must NOT be a stop: answers are generated
        # after it (only the model's EOS token stops the server, by default).
        self.assertNotIn("\x3c/think\x3e", cfg["generation_kwargs"]["until"])

    def test_aime25_override_process_results_is_importable_spec(self):
        cfg = self._load("aime25.yaml")
        # No utils.py lives next to the override; the spec must resolve via
        # the package-import fallback in lm_eval's yaml loader.
        self.assertEqual(cfg["process_results"],
                         "lm_eval.tasks.aime.utils.process_results")


if __name__ == "__main__":
    unittest.main()