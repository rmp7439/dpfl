"""Regression tests for checkpoint isolation and unsafe resume rejection."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters
from scripts.run_federated import CheckpointingFedAvg


class TestCheckpointSafety(unittest.TestCase):
    def test_checkpoint_records_are_run_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = ndarrays_to_parameters([np.array([1.0], dtype=np.float32)])
            result = FitRes(status=Status(Code.OK, ""), parameters=params,
                            num_examples=10, metrics={"client_id": "0",
                            "sample_rate": 0.1, "dp_steps": 10, "sigma": 1.0})
            for name in ("a", "b"):
                strategy = CheckpointingFedAvg(run_config={"num_clients": 1,
                    "out_dir": str(root / name)})
                # Catch any attempted write to the old shared directory without
                # relying on existing files in the user's working tree.
                import os
                original_makedirs = os.makedirs
                def guarded_makedirs(path, *args, **kwargs):
                    if Path(path) == Path("results/checkpoints"):
                        raise AssertionError("Unexpected shared checkpoint directory")
                    return original_makedirs(path, *args, **kwargs)
                with patch("scripts.run_federated.os.makedirs", side_effect=guarded_makedirs):
                    strategy.aggregate_fit(1, [(None, result)], [])
                checkpoint = root / name / "checkpoints"
                self.assertTrue((checkpoint / "round_1.npz").is_file())
                stats = json.loads((checkpoint / "round_1_stats.json").read_text())
                self.assertEqual(stats[0]["client_id"], "0")
                self.assertEqual(stats[0]["dp_steps"], 10)

    def test_private_resume_is_rejected_before_loading_checkpoint(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "run_federated.py"
        result = subprocess.run([sys.executable, str(script), "--enable-dp",
                                 "--resume", "nonexistent_checkpoint.npz"],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Private checkpoint resume is disabled", result.stderr)


if __name__ == "__main__":
    unittest.main()
