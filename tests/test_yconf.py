# tests/test_yconf.py
# Regression tests for the YAML config bridge (scripts/yconf.py) and the
# configs/settings.yaml + configs/models.yaml files it serves.
import os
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

    def test_menu_indices_map_to_ids(self):
        first = yconf.download_id(1)
        self.assertEqual(first, "all")
        with self.assertRaises(yconf.ConfigError):
            yconf.download_id(99)

    def test_unknown_download_id_raises(self):
        with self.assertRaises(yconf.ConfigError):
            yconf.download_files("does-not-exist")


if __name__ == "__main__":
    unittest.main()