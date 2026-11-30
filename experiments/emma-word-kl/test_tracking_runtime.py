"""Regression tests for job 540959's inherited login-node W&B service token."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run
from tracking_runtime import check_online_logging, isolated_tracking_environment


class TrackingRuntimeTests(unittest.TestCase):
    def test_live_check_refuses_disabled_or_offline_logging(self):
        for change in ({"WANDB_MODE": "offline"}, {"WANDB_MODE": "disabled"},
                       {"WANDB_MODE": "online", "WANDB_DISABLED": "true"}):
            with self.subTest(change=change), patch.dict(os.environ, change):
                # Must reject before reading config, creating output or importing W&B.
                self.assertRaisesRegex(
                    RuntimeError, "Online W&B logging is required", check_online_logging,
                    Path("missing-config"), Path("missing-output"),
                )

    def test_removes_service_addresses_but_keeps_authentication_and_logging_mode(self):
        source = {"WANDB_SERVICE": "3-123-unix-/tmp/missing-login/socket",
                  "_WANDB_SERVICE": "2-123-tcp-localhost-1",
                  "WANDB_API_KEY": "test-only-placeholder", "WANDB_BASE_URL": "https://example.invalid",
                  "WANDB_PROJECT": "project", "WANDB_ENTITY": "entity", "WANDB_MODE": "online",
                  "WANDB_DISABLED": "false", "CUDA_VISIBLE_DEVICES": "0,1,2,3"}
        clean = isolated_tracking_environment(source)
        self.assertNotIn("WANDB_SERVICE", clean)
        self.assertNotIn("_WANDB_SERVICE", clean)
        for key in set(source) - {"WANDB_SERVICE", "_WANDB_SERVICE"}:
            self.assertEqual(clean[key], source[key])
        self.assertIn("WANDB_SERVICE", source)  # Do not mutate a caller's live service.

    def test_slurm_entrypoint_clears_tokens_before_running_controller(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            python = root / ".venv-h200/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text('#!/bin/sh\n'
                              'test "${WANDB_SERVICE+x}" != x || exit 71\n'
                              'test "${_WANDB_SERVICE+x}" != x || exit 72\n'
                              'test "$WANDB_BASE_URL" = "https://example.invalid" || exit 73\n'
                              'test "$WANDB_MODE" = online || exit 74\n')
            python.chmod(0o755)
            env = {**os.environ, "SLURM_SUBMIT_DIR": str(root), "STOCH_PROJECT_DIR": str(root),
                   "WANDB_SERVICE": "stale", "_WANDB_SERVICE": "stale",
                   "WANDB_BASE_URL": "https://example.invalid"}
            subprocess.run(["bash", str(Path(__file__).parent / "policy.sbatch")],
                           env=env, check=True, timeout=10)

    def test_all_controller_stages_are_isolated_and_logging_failure_stops_before_models(self):
        for fail_logging in (False, True):
            with self.subTest(fail_logging=fail_logging), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "outputs").mkdir()
                (root / "run-config.json").write_text(json.dumps({"train_budget_seconds": 16200}))
                launches = []

                class Process:
                    pid = 123

                    def __init__(self, command, **kwargs):
                        launches.append((command, kwargs))
                        env = kwargs["env"]
                        assert "WANDB_SERVICE" not in env and "_WANDB_SERVICE" not in env
                        assert env["WANDB_MODE"] == "online"
                        assert env["WANDB_BASE_URL"] == "https://example.invalid"
                        self.returncode = 1 if fail_logging else 0
                        if "tracking_runtime.py" in command and not fail_logging:
                            p = Path(command[command.index("--output") + 1])
                            p.mkdir()
                            (p / "logging-ready.json").write_text('{"passed": true}')
                        if "calibrate.py" in command:
                            (root / "outputs/reward-ready.json").write_text(
                                '{"wandb_url": "https://example.invalid/calibration"}')

                    def wait(self, timeout):
                        return self.returncode

                    def poll(self):
                        return self.returncode

                env = {"CUDA_VISIBLE_DEVICES": "0,1,2,3", "SLURM_JOB_ID": "test",
                       "WANDB_SERVICE": "3-123-unix-/tmp/missing-login/socket",
                       "_WANDB_SERVICE": "stale", "WANDB_BASE_URL": "https://example.invalid"}
                limits = {"allocation_seconds": 18000, "gpus": 4, "calibration_seconds": 600,
                          "controller_reserve_seconds": 60, "evaluation_reserve_seconds": 1800}
                with patch.object(run, "ROOT", root), patch.object(run, "preflight_gpu"), \
                     patch.object(run, "allocation_limits", return_value=limits), \
                     patch.object(run.subprocess, "Popen", Process), \
                     patch.object(run.signal, "signal"), patch.dict(os.environ, env):
                    if fail_logging:
                        self.assertRaisesRegex(
                            RuntimeError, "Online logging preflight failed", run.run
                        )
                    else:
                        run.run()
                self.assertIn("tracking_runtime.py", launches[0][0])
                self.assertNotIn("torch.distributed.run", launches[0][0])
                self.assertEqual(len(launches), 1 if fail_logging else 3)
                if not fail_logging:
                    for command, _ in launches[1:]:
                        self.assertIn("torch.distributed.run", command)
                summary = json.loads((root / "outputs/budget-test/summary.json").read_text())
                self.assertEqual(summary["policy_started"], not fail_logging)

    def test_real_sdk_starts_service_with_missing_parent_socket_in_input_environment(self):
        # Offline ONLY for this local IPC regression; production explicitly requires online.
        # No network request, external run, API key or GPU is needed for this test.
        with tempfile.TemporaryDirectory() as folder:
            script = '''import os, sys
import wandb
assert "WANDB_SERVICE" not in os.environ
assert "_WANDB_SERVICE" not in os.environ
r = wandb.init(mode="offline", project="stoch-ipc-regression", dir=sys.argv[1])
r.log({"ipc_ok": 1})
r.finish()
'''
            dirty = {**os.environ, "WANDB_SERVICE": "3-123-unix-/tmp/missing-login/socket",
                     "_WANDB_SERVICE": "2-123-tcp-localhost-1", "WANDB_MODE": "offline"}
            result = subprocess.run([sys.executable, "-c", script, folder],
                                    env=isolated_tracking_environment(dirty),
                                    capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
