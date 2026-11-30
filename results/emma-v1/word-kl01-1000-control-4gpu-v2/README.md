# Corrected matched control: job 543298

Submitted November 30, 2026, at **11:12 a.m. Pacific**, following explicit user
authorization. At submission verification, Slurm reports **PENDING (Priority)**
with no estimated start. There are no model results yet.

This replaces failed setup job 540959, which completed zero policy updates.
The actor starts fresh; no failed-run checkpoint or rollouts are reused.
The control matches completed job 535088's scientific configuration except
word-KL weight **0.1 instead of 0.5**. The runtime additionally fixes W&B service
isolation and checks online logging before models load.

| Setting | Value |
|---|---:|
| REINFORCE updates / training answers | 1,000 / 16,000 |
| H200 GPUs | 4 |
| Quality / word-KL weight | 1 / 0.1 |
| Length / reference-policy KL weight | 0.2 / 0.002 |
| EOS penalty / requested words | 0.1 / 250--350 |
| Learning rate / warmup | 5e-6 / 50 updates |
| Seed / global batch | 42 / 16 |
| Maximum allocation | 5 hours / 20 GPU-hours |
| Final evaluation reserve | 30 minutes |

Expected runtime is approximately **4--4.5 hours after allocation**, based on
the completed 0.5 run; queue time and actual duration may differ. The unchanged
test panel has sixteen prompts with four answers each. This is a single-seed,
exploratory comparison using the training judge, not independent human review.

All **57 CPU tests passed** on Tillicum, and live W&B service startup, metric
upload and history readback were verified. See [logging validation](../logging-fix-20261130/).
Online W&B remains mandatory for preflight, calibration and training. Stale
service addresses are removed from the submission, batch and stage environments.
No grid, extra seeds, automatic retries or automatic continuation were submitted.

Remote runtime:
`/gpfs/projects/mathai/permuformer2/yash_data/stoch/experiments/emma-kl01-1000-control-4gpu-v2`.

`submission.json` records the new authorization and job ID. `run_config.json`,
`preflight.json` and `source-manifest.json` preserve the approved settings and
deployed source/data hashes. The separate logging smoke run is not a training
result; actual calibration/policy W&B links will be recorded when the job starts.
