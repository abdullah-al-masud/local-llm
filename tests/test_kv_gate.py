# tests/test_kv_gate.py
# Regression tests for the Q3 KV quality gate tooling:
#   scripts/eval/quality/kv_quality_gate.sh   (run/compare wrapper)
#   scripts/eval/quality/kv_gate_compare.py  (bundle diff + threshold verdict)
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "scripts" / "eval" / "quality" / "kv_gate_compare.py"
GATE = ROOT / "scripts" / "eval" / "quality" / "kv_quality_gate.sh"

sys.path.insert(0, str(ROOT / "scripts"))
import yconf  # noqa: E402


def write_bundle(directory: Path, results: dict, max_length: int = 65536) -> Path:
    """Create a synthetic lm-eval result bundle (results_<ts>.json)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "results_2026-12-30T00-00-00.000000.json"
    path.write_text(json.dumps({
        "results": results,
        "lm_eval_version": "0.4.13",
        "max_length": max_length,
        "date": "2026-12-30",
        "model_name": "test-model",
    }))
    return directory


class GateCompareTests(unittest.TestCase):
    def _run(self, a: Path, b: Path, *extra):
        return subprocess.run(
            [sys.executable, str(COMPARE), str(a), str(b), *extra],
            text=True, capture_output=True, timeout=30)

    def test_identical_bundles_pass(self):
        results = {"gsm8k": {"exact_match,strict-match": 0.87,
                             "exact_match,strict-match_stderr": 0.01}}
        with tempfile.TemporaryDirectory() as tmp:
            a = write_bundle(Path(tmp) / "a", results)
            b = write_bundle(Path(tmp) / "b", results)
            r = self._run(a, b)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("GATE PASS", r.stdout)

    def test_regression_beyond_delta_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_bundle(Path(tmp) / "a",
                             {"humaneval": {"pass@1,create_test": 0.84}})
            b = write_bundle(Path(tmp) / "b",
                             {"humaneval": {"pass@1,create_test": 0.70}})
            r = self._run(a, b)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("GATE FAIL", r.stdout)
            self.assertIn("humaneval", r.stdout)

    def test_small_delta_within_threshold_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_bundle(Path(tmp) / "a",
                             {"gsm8k": {"exact_match,strict-match": 0.870}})
            b = write_bundle(Path(tmp) / "b",
                             {"gsm8k": {"exact_match,strict-match": 0.875}})
            r = self._run(a, b)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_stderr_and_metadata_keys_are_not_gated(self):
        # *_stderr, sample_len, name, alias must not appear as metrics.
        with tempfile.TemporaryDirectory() as tmp:
            a = write_bundle(Path(tmp) / "a", {
                "gsm8k": {"exact_match,strict-match": 0.87,
                          "exact_match,strict-match_stderr": 0.01,
                          "sample_len": 1319, "name": "gsm8k",
                          "alias": "gsm8k"}})
            b = write_bundle(Path(tmp) / "b", {
                "gsm8k": {"exact_match,strict-match": 0.87,
                          "exact_match,strict-match_stderr": 0.99,
                          "sample_len": 5, "name": "gsm8k", "alias": "gsm8k"}})
            r = self._run(a, b)
            # If *_stderr were treated as a metric, the 0.01-vs-0.99 gap would
            # fail the gate — a PASS proves the metadata keys were skipped.
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("GATE PASS", r.stdout)

    def test_mismatched_max_length_warns(self):
        # Gotcha #6: bundles run under different harness max_length truncated
        # prompts differently — the gate must surface that.
        with tempfile.TemporaryDirectory() as tmp:
            a = write_bundle(Path(tmp) / "a",
                             {"gsm8k": {"exact_match,strict-match": 0.87}},
                             max_length=2048)
            b = write_bundle(Path(tmp) / "b",
                             {"gsm8k": {"exact_match,strict-match": 0.87}},
                             max_length=65536)
            r = self._run(a, b)
            self.assertIn("WARNING", r.stdout)
            self.assertIn("max_length", r.stdout)

    def test_no_shared_tasks_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_bundle(Path(tmp) / "a", {"gsm8k": {"exact_match,none": 0.5}})
            b = write_bundle(Path(tmp) / "b", {"humaneval": {"pass@1,x": 0.5}})
            r = self._run(a, b)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_missing_results_dir_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self._run(Path(tmp) / "nope", Path(tmp))
            self.assertNotEqual(r.returncode, 0)


class GateScriptTests(unittest.TestCase):
    def test_usage_without_args(self):
        r = subprocess.run(["bash", str(GATE)], text=True,
                           capture_output=True, timeout=30)
        self.assertEqual(r.returncode, 2)
        self.assertIn("run", r.stderr)
        self.assertIn("compare", r.stderr)

    def test_speed_profiles_map_to_kv_types(self):
        # The gate's restart hints rely on this mapping (settings.yaml).
        self.assertEqual(
            yconf._dig(yconf.load_settings(), "speed_profiles.baseline.kv"),
            "q8_0")
        self.assertEqual(
            yconf._dig(yconf.load_settings(), "speed_profiles.maxspeed.kv"),
            "q4_0")

    def test_run_rejects_wrong_kv_server(self):
        # Preflight must abort BEFORE any eval traffic when the running
        # server's -ctk does not match the requested KV type. Only meaningful
        # when a llama-server is actually running; skipped otherwise.
        probe = subprocess.run(["pgrep", "-x", "llama-server"],
                               text=True, capture_output=True, timeout=10)
        if probe.returncode != 0:
            self.skipTest("no llama-server running")
        cmdline = subprocess.run(
            ["ps", "-o", "args=", "-p", probe.stdout.split()[0]],
            text=True, capture_output=True, timeout=10).stdout
        if "-ctk q4_0" not in cmdline:
            self.skipTest("running server is not a q4_0 server")
        r = subprocess.run(
            ["bash", str(GATE), "run", "q8_0", "smoke"],
            text=True, capture_output=True, timeout=60)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("q8_0", r.stderr)
        self.assertIn("q4_0", r.stderr)


if __name__ == "__main__":
    unittest.main()