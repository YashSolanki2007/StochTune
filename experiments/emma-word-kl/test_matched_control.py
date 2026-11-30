"""Check the scientific match and the exact allocation/approval boundaries."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import preflight_gpu
import run
from prepare_matched_control import matched_control_profile
from prepare_stronger_kl import stronger_kl_profile
from stage_runtime import stage


class MatchedControlTests(unittest.TestCase):
    def test_only_distribution_weight_changes_scientific_configuration(self):
        control = matched_control_profile()
        reference = stronger_kl_profile()
        changed = {k for k in set(control) | set(reference)
                   if control.get(k) != reference.get(k)}
        self.assertEqual(changed, {"distribution_weight", "experiment_profile", "wandb_group",
                                   "authorization", "experiment_purpose"})
        self.assertEqual(control["distribution_weight"], 0.1)
        self.assertFalse(control["gpu_submission_authorized"])
        self.assertNotIn("resume_checkpoint", control)

    def test_staged_control_passes_but_rejects_unmatched_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = matched_control_profile()
            config_path = root / "control.json"
            config_path.write_text(json.dumps(cfg))
            runtime = root / "runtime"
            stage(runtime, config_path)
            script = (runtime / "policy.sbatch").read_text()
            self.assertIn("#SBATCH --time=05:00:00", script)
            self.assertIn("#SBATCH --gres=gpu:4", script)
            with patch.object(preflight_gpu, "ROOT", runtime):
                result = preflight_gpu.preflight_gpu(False)
                self.assertEqual(result["gpu_wall_seconds"], 18000)
                self.assertEqual(result["gpus"], 4)
                with patch.object(run.subprocess, "Popen") as launch:
                    self.assertRaises(PermissionError, run.run)
                    launch.assert_not_called()
                (runtime / "deployment-manifest.json").unlink()
                for change in [{"distribution_weight": 0.5}, {"steps": 500},
                               {"length_penalty_weight": 0}, {"warmup_steps": 100},
                               {"reference_kl_beta": 0.02}, {"requested_gpus": 2},
                               {"requested_allocation_seconds": 21600}]:
                    (runtime / "run-config.json").write_text(json.dumps({**cfg, **change}))
                    self.assertRaises(AssertionError, preflight_gpu.preflight_gpu, False)


if __name__ == "__main__":
    unittest.main()
