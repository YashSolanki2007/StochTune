# W&B service isolation fix: November 30, 2026

Job 540959 failed before policy training because `sbatch --export=ALL` carried
the submitting process's `WANDB_SERVICE` token into the compute node. W&B
0.31.0 interpreted that token as an existing service and tried to connect to
the login-node Unix socket, which did not exist on the compute node. API/project
access checks alone did not exercise this host-local connection path.

The fix removes only `WANDB_SERVICE` and legacy `_WANDB_SERVICE` at the Slurm
entrypoint and from each independent controller-stage environment. Credentials
and project/base URL settings are retained. A bounded, online logging preflight
now runs before calibration/model loading. It must start a fresh service,
upload a metric and finish before the controller launches models. Subsequent
calibration and policy processes independently start fresh services. Logging
failure still stops execution; no offline production fallback or automatic
retry is introduced.

Validation:

- **57 CPU tests passed on Tillicum**, including all existing distributed/reward
  checks and five new logging regression tests.
- The actual Slurm shell entrypoint rejects inherited service addresses before
  its Python controller starts. Controller tests check all three subprocess
  environments and failure-before-model behavior.
- The installed SDK starts a new service successfully after sanitizing
  deliberately invalid socket tokens. That local IPC unit test uses an offline
  scratch run only; the production path explicitly rejects offline/disabled mode.
- A separate **online, CPU-only smoke run** on Tillicum starts with deliberately
  invalid inherited tokens, logs, finishes and syncs. Its final state, summary
  flag and history metric were independently read back using the W&B API.
- Ruff and whitespace checks pass. Fixed-runtime preflight confirms data/source
  hashes and keeps GPU authorization disabled.

[Online logging smoke run](https://forge.coreweave.com/wandb/yash2007-university-of-washington/stochastic-llm/runs/e556uf26)
is tagged `logging-preflight` / `no-training`; it contains no model results.
The smoke test used zero GPUs and submitted zero GPU jobs. API history/summary
became visible after backend propagation; the saved verification records the
successful readback, not an assumption based on local finish alone.

Fixed runtime on Tillicum:
`/gpfs/projects/mathai/permuformer2/yash_data/stoch/experiments/emma-kl01-1000-control-4gpu-v2`.
It preserves the proposed matched control's weights and schedule, with the
logging-only runtime fix. Its config is unapproved for GPU submission. The
original failed runtime/logs are preserved. No replacement training allocation
was submitted as part of this repair. The user subsequently requested a new
submission; [replacement job 543298](../word-kl01-1000-control-4gpu-v2/) uses
this corrected runtime, with actual GPU authorization recorded separately.

`cpu-tests.txt` records the full 57-test run; `logging-regression-tests.txt`
records the final five tests after formatting updates. `preflight.json`,
`source-manifest.json`, `run_config.json`, `logging-ready.json` and
`api-verification.json` capture the staged source hashes, approval state and
live online result.
