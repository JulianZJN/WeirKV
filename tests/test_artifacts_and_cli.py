"""End-to-end CPU tests for artifact checksums, CLI subcommands, dry-runs, and figure generation."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from weirkv import cli
from weirkv.runtime import bench_service, bench_stream
from weirkv.vllm import bench_openhands, bench_recovery, bench_synchronous
from weirkv.vllm.boundary import VLLMRecoveryConfig


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"


class TestArtifactsAndCLI(unittest.TestCase):
    def test_artifact_manifest_checksums(self) -> None:
        manifest = json.loads((ART_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(manifest["total_files"], 15)
        self.assertLess(manifest["total_bytes"], 512 * 1024)  # curated artifacts stay tiny (< 512 KB)
        for entry in manifest["files"]:
            fp = ART_DIR / entry["path"]
            self.assertTrue(fp.exists(), f"Missing artifact: {entry['path']}")
            actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, entry["sha256"], f"Checksum mismatch for {entry['path']}")

    def test_cli_decide_and_verify_paper(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["decide", "--profile", str(ART_DIR / "stream/theta_stream.csv"), "--burst", "8", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["recommended_limit"], 3)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli.main(["verify-paper", "--artifacts", str(ART_DIR)])
        self.assertEqual(rc2, 0)
        self.assertIn("Sign accuracy: 11/11", buf2.getvalue())

    def test_gpu_entry_points_safe_dry_run(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli.main(["profile", "stream", "--model", "Qwen/Qwen3-8B"]), 0)
            self.assertEqual(cli.main(["profile", "vllm", "--model", "Qwen/Qwen3-8B"]), 0)
            self.assertEqual(bench_stream.main(["--model", "Qwen/Qwen3-8B"]), 0)
            self.assertEqual(bench_service.main(["--model", "Qwen/Qwen3-8B"]), 0)
            self.assertEqual(bench_synchronous.main(["--model", "Qwen/Qwen3-8B"]), 0)
            self.assertEqual(bench_recovery.main(["--model", "Qwen/Qwen3-8B"]), 0)
            self.assertEqual(bench_openhands.main(["--model", "Qwen/Qwen3-8B", "--dataset-dir", "runs/oh"]), 0)
        self.assertIn("[DRY-RUN]", buf.getvalue())

        cfg_tp4 = VLLMRecoveryConfig.from_model_config("Qwen/Qwen3-8B", tp_size=4, context_tokens=38912)
        self.assertEqual(cfg_tp4.num_kv_heads_per_gpu, 2)
        cfg_14b = VLLMRecoveryConfig.from_model_config("Qwen/Qwen2.5-14B", tp_size=2, context_tokens=16634)
        self.assertEqual(cfg_14b.num_layers, 48)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib") is not None, "matplotlib optional dependency not installed")
    def test_cli_figures_rebuild_into_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["figures", "--out", tmp])
            self.assertEqual(rc, 0)
            pdfs = list(Path(tmp).glob("*.pdf"))
            self.assertEqual(len(pdfs), 4)


if __name__ == "__main__":
    unittest.main()
