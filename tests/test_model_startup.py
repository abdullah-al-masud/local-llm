import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gguf_info


def write_gguf(path, name="Test model", arch="test", layers=4, ctx=32768):
    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    metadata = [
        ("general.name", 8, string(name)),
        ("general.architecture", 8, string(arch)),
    ]
    if layers is not None:
        metadata.append((arch + ".block_count", 4, struct.pack("<I", layers)))
    if ctx is not None:
        metadata.append((arch + ".context_length", 4, struct.pack("<I", ctx)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(metadata)))
        for key, value_type, value in metadata:
            file.write(string(key) + struct.pack("<I", value_type) + value)


class DiscoveryTests(unittest.TestCase):
    def test_shards_are_grouped_per_directory_and_incomplete_sets_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ("a", "b"):
                for part in (1, 2):
                    write_gguf(root / directory / f"model-{part:05d}-of-00002.gguf")
            write_gguf(root / "c" / "model-00002-of-00002.gguf")
            write_gguf(root / "a" / "dflash-model.gguf")
            entries = gguf_info.scan_dir(str(root))
            self.assertEqual(len(entries), 2)
            for entry in entries:
                self.assertEqual(entry["shard_count"], 2)
                self.assertEqual(entry["bytes"], sum(p.stat().st_size for p in Path(entry["path"]).parent.glob("model-*.gguf")))

    def test_scan_dirs_merges_roots_and_dedupes(self):
        # Per-model search_dirs (models.yaml): models on different disks are
        # discovered together; overlapping roots must not double-list.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ssd, hdd = root / "ssd", root / "hdd"
            write_gguf(ssd / "hot.gguf", name="Hot model")
            write_gguf(hdd / "bulk.gguf", name="Bulk model")
            entries = gguf_info.scan_dirs([str(ssd), str(hdd), str(ssd)])
            self.assertEqual(sorted(e["name"] for e in entries),
                             ["Bulk model", "Hot model"])


class RegistryAliasTests(unittest.TestCase):
    # G2: server aliases come from the models.yaml registry (single source of
    # truth), with alias_for_basename() fallbacks when the registry is absent.
    def test_registry_alias_wins_for_registered_model(self):
        self.assertEqual(
            gguf_info.alias_for(
                "/hdd/downloads/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                "Qwen4-35B-A3B"),
            "qwen4-35b-a3b,qwen4")

    def test_historical_aliases_survive_reorg(self):
        # Saved benchmark tags use these; the registry must keep serving them.
        self.assertEqual(
            gguf_info.alias_for(
                "/x/DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf",
                "DeepSeek-R1-Distill-Qwen-32B"),
            "deepseek-r1-distill-qwen-32b")
        self.assertEqual(
            gguf_info.alias_for(
                "/x/qwen2.5-coder-1.5b-instruct-q8_0.gguf",
                "Qwen2.5-Coder-1.5B-Instruct"),
            "qwen2.5-coder-1.5b-instruct-q8_0")

    def test_unregistered_model_falls_back_to_filename_stem(self):
        self.assertEqual(
            gguf_info.alias_for("/x/My-Odd-Model-Q8_0.gguf", "My Odd Model"),
            "my-odd-model-q8_0")


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.models = root / "models"
        self.models.mkdir()
        self.bin = root / "bin"
        self.bin.mkdir()
        self.args = root / "args"
        for name, body in {
            "nvidia-smi": "echo 23000",
            "pgrep": "exit 1",
            "llama-server": 'printf "%s\\n" "$@" > "$ARGS_FILE"; echo "${SERVER_MESSAGE:-server started}"; exit "${SERVER_RC:-0}"',
        }.items():
            path = self.bin / name
            path.write_text("#!/usr/bin/env bash\n" + body + "\n")
            path.chmod(0o755)
        self.env = os.environ.copy()
        self.env.update({
            "HOME": str(root),
            "LOCAL_LLM_MODEL_DIR": str(self.models),
            "LOCAL_LLM_LOG_DIR": str(root),
            "LOCAL_LLM_BIN_DIR": str(self.bin),
            "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
            "ARGS_FILE": str(self.args),
            "LLM_VRAM_WAIT": "0",
        })
        for key in ("LLM_MODEL", "LLM_CTX", "LLM_VRAM", "LLM_NGL",
                    "LLM_MMPROJ", "LLM_VISION", "LLM_KV", "LLM_DRY_RUN"):
            self.env.pop(key, None)

    def run_launcher(self, model, **env):
        self.env.update({"LLM_MODEL": str(model), **env})
        return subprocess.run(
            ["bash", str(ROOT / "scripts" / "start_server.sh")],
            env=self.env, text=True, capture_output=True, timeout=30,
        )

    def test_auto_fit_and_no_unrelated_root_projector(self):
        model = self.models / "text.gguf"
        write_gguf(model)
        write_gguf(self.models / "mmproj-F16.gguf")
        result = self.run_launcher(model)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        args = self.args.read_text().splitlines()
        self.assertEqual(args[args.index("-ngl") + 1], "auto")
        self.assertIn("--fit", args)
        self.assertNotIn("--mmproj", args)
        self.assertIn("coder-primary", args[args.index("--alias") + 1])

    def test_qwen_root_projector_and_explicit_cpu_target(self):
        model = self.models / "qwen" / "qwen4.gguf"
        write_gguf(model, name="Qwen4", arch="qwen4exp")
        projector = self.models / "mmproj-F16.gguf"
        write_gguf(projector)
        result = self.run_launcher(model, LLM_VRAM="0")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        args = self.args.read_text().splitlines()
        self.assertEqual(args[args.index("-ngl") + 1], "0")
        self.assertEqual(args[args.index("--mmproj") + 1], str(projector))

    def test_empty_metadata_fields_and_server_failure_are_reported(self):
        model = self.models / "unknown.gguf"
        write_gguf(model, layers=None, ctx=None)
        result = self.run_launcher(model, SERVER_RC="7", SERVER_MESSAGE="invalid model")
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        self.assertIn("0.0 GB", result.stdout)
        self.assertIn("invalid model", result.stderr)
        self.assertIn("exited with code 7", result.stderr)

    def test_missing_explicit_projector_fails(self):
        model = self.models / "text.gguf"
        write_gguf(model)
        result = self.run_launcher(model, LLM_MMPROJ=str(self.models / "missing.gguf"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LLM_MMPROJ not found", result.stderr)
        self.assertFalse(self.args.exists())

    def test_hybrid_target_without_layer_metadata_fails(self):
        model = self.models / "unknown.gguf"
        write_gguf(model, layers=None)
        result = self.run_launcher(model, LLM_VRAM="12")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot estimate hybrid GPU layers", result.stderr)
        self.assertFalse(self.args.exists())


if __name__ == "__main__":
    unittest.main()
