# Matched word-KL 0.1 control: job 540959

Submitted November 29, 2026, at 4:38 p.m. America/Los_Angeles. Job 540959
started November 30 at 02:09:35 Pacific and **failed after 26 seconds** with
exit 1:0. It completed **zero policy updates**. W&B inherited a login-node
service socket through the submission environment and failed to initialize
calibration logging on the compute node. This is an infrastructure failure,
not a policy-performance result. See `controller-summary.json` and
`calibration-failure.txt`.

The runtime fix is documented in [logging startup validation](../logging-fix-20261130/).
The failed runtime and original submission hashes are preserved unchanged.
The corrected replacement was subsequently authorized and submitted as
[job 543298](../word-kl01-1000-control-4gpu-v2/) on November 30.

This run matches completed stronger-weight job 535088's fresh 1,000-step
schedule and changes only the scientific setting `distribution_weight` from
0.5 to 0.1. Runtime/data files are byte-identical; profile names, authorization
metadata and the CPU preflight guard differ to identify the new control.

| Setting | Value |
|---|---:|
| Target updates / training answers | 1,000 / 16,000 |
| H200 GPUs | 4 |
| Quality / word-KL weight | 1 / 0.1 |
| Length / reference-policy KL weight | 0.2 / 0.002 |
| EOS penalty | 0.1 |
| Requested words | 250--350 |
| Learning rate / warmup | 5e-6 / 50 updates |
| Seed / global batch | 42 / 16 |
| Maximum allocation | 5 hours / 20 GPU-hours |
| Final evaluation reserve | 30 minutes |

All 52 CPU tests passed on Tillicum before submission; online W&B project
access was verified. The controller requires online logging for calibration
and training. No extra jobs, grid search, automatic retries or continuation
were submitted. Expected runtime is approximately 4--4.5 hours after allocation,
based on job 535088; queue time and exact completion time remain uncertain.

Remote runtime:
`/gpfs/projects/mathai/permuformer2/yash_data/stoch/experiments/emma-kl01-1000-control-4gpu-v1`.

`submission.json`, `run_config.json`, `preflight.json`, `cpu-tests.txt`,
`matched-control-verification.json` and `source-manifest.json` record the
authorization, settings, checks and hashes. Final analysis will compare raw KL,
JSD, judge quality, length compliance and count-matched diagnostics with job
535088, without treating the shared training judge as independent human review.
The failed job produced no such evaluation.
