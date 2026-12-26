# Corrected matched control: job 543298

Submitted November 30, 2026, at **11:12 a.m. Pacific**, following explicit user
authorization. The run **completed all 1,000 updates / 16,000 training answers**
on November 30, starting 16:16:42 and ending 20:13:35 Pacific, exit 0:0.
Elapsed allocation time is **3h56m53s** (15.792 H200-hours). The corrected online
logging preflight, judge calibration and policy stages all succeeded.

| Final test metric | Base | KL weight 0.1 | Matched KL weight 0.5 |
|---|---:|---:|---:|
| Raw word KL | 0.51122 | 0.56819 | 0.45678 |
| JSD | 0.06643 | 0.07384 | 0.06159 |
| Raw judge quality | 0.78261 | 0.87639 | 0.84438 |
| In 250--350 words | 25/64 | 49/64 | 33/64 |
| Mean words | 273.5 | 306.4 | 335.0 |

The low-weight control improves judge score and length compliance, while raw
KL worsens 11.14% versus base. The 0.5 run has 19.61% lower KL at the same
training budget, with lower judge score and compliance. One seed and reused
test prompts limit interpretation. Full evaluation samples/metrics, history,
checkpoint pointer and W&B identity are archived here. The manuscript's
recomputed count and prompt diagnostics are under `paper/preprint/analysis/`.

[Completed W&B policy run](https://forge.coreweave.com/wandb/yash2007-university-of-washington/stochastic-llm/runs/xlhxdyv7).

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

The unchanged test panel has sixteen prompts with four answers each. This is a single-seed,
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
