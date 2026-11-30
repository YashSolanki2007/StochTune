"""Prepare the weight-0.1 control matched to completed 1,000-step job 535088."""

import argparse
import json
from pathlib import Path

from prepare_stronger_kl import stronger_kl_profile
from stage_runtime import stage


def matched_control_profile():
    cfg = stronger_kl_profile()
    cfg.update(
        experiment_profile="emma-word-kl01-1000-control-4gpu-v1",
        wandb_group="emma-word-kl01-1000-control-4gpu-v1",
        distribution_weight=0.1,
        authorization="Prepared matched control; spending approval is recorded in the deployed "
        "configuration after checks. User authorized this single run on November 29, 2026.",
        experiment_purpose="Matched control for job 535088: same fresh actor, seed 42, "
        "1000-step cosine schedule, 50 warmup steps, four H200s, global batch 16, "
        "quality 1, length 0.2, reference-policy KL 0.002, EOS 0.1. Only the "
        "word-KL weight changes from 0.5 to 0.1. No search, extra seeds or automatic retries.",
    )
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    config_path = output.with_suffix(".json") if args.stage else output
    if config_path.exists():
        raise FileExistsError(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = matched_control_profile()
    config_path.write_text(json.dumps(cfg, indent=2) + "\n")
    if args.stage:
        stage(output, config_path)
    print(json.dumps({"prepared": str(output), "steps": cfg["steps"],
                      "word_kl_weight": cfg["distribution_weight"],
                      "maximum_gpu_hours": 20, "jobs_submitted": 0}))
