"""Isolate W&B service connections across hosts and independent stage processes."""

import argparse
import json
import os
from pathlib import Path

# W&B 0.31 uses WANDB_SERVICE; older SDKs used _WANDB_SERVICE. These are
# process/host-local service addresses, not authentication or project settings.
SERVICE_ENV_KEYS = ("WANDB_SERVICE", "_WANDB_SERVICE")


def isolated_tracking_environment(source):
    """Copy an environment without inheriting another process's W&B socket."""
    return {key: value for key, value in source.items() if key not in SERVICE_ENV_KEYS}


def check_online_logging(config_path, output):
    # Run only in a dedicated fresh process, before importing/initializing W&B.
    for key in SERVICE_ENV_KEYS:
        os.environ.pop(key, None)
    if os.environ.get("WANDB_MODE", "online") != "online" or os.environ.get(
        "WANDB_DISABLED", "false"
    ).lower() in ("1", "true", "yes"):
        raise RuntimeError("Online W&B logging is required; no offline fallback")

    import wandb

    cfg = json.loads(config_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    run = wandb.init(
        entity=cfg["wandb_entity"],
        project=cfg["wandb_project"],
        group=cfg["wandb_group"],
        name=f"emma-logging-preflight-{os.environ.get('SLURM_JOB_ID', 'cpu')}",
        job_type="logging-preflight",
        tags=["logging-preflight", "no-training"],
        config={"purpose": "Verify fresh service and online logging before model loading",
                "training_steps": 0, "experiment_profile": cfg["experiment_profile"]},
        mode="online",
        dir=str(output),
        settings=wandb.Settings(base_url=cfg["wandb_base_url"], init_timeout=60),
    )
    try:
        if run.settings.mode != "online" or not run.url:
            raise RuntimeError("W&B did not create an online run")
        run.log({"logging_preflight/ok": 1}, step=0)
        run.summary["logging_preflight_passed"] = True
        report = {"passed": True, "mode": "online", "wandb_run_id": run.id,
                  "wandb_url": run.url, "training_steps": 0}
    except BaseException:
        run.finish(exit_code=1)
        raise
    else:
        # Do not mark success until the service has flushed and finished.
        run.finish(exit_code=0)
        (output / "logging-ready.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_online_logging(args.config, args.output)
