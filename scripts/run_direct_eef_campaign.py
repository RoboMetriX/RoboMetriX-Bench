"""Run one node of a shared multi-model evaluation campaign, or inspect its progress."""

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robometricx.cli.eef_campaign import Campaign, CampaignConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--node", required=True)
    run.add_argument("--gpus", default="all")
    commands.add_parser("status")
    retry = commands.add_parser("retry")
    retry.add_argument("--model", required=True)
    args = parser.parse_args()
    try:
        config = CampaignConfig.model_validate(yaml.safe_load(args.config.read_text()))
        campaign = Campaign(config, PROJECT_ROOT)
        if args.command == "status":
            status = campaign.status()
            print(f"Valid episodes: {status['completed']}/{status['requested']}")
            print(f"{'Model':30s} {'QA':>9s} {'Original':>9s} {'Invalid':>8s} {'Remaining':>10s}")
            for profile in campaign.profiles:
                rows = [row for row in status["models"] if row["model"] == profile.policy.model]
                counts = {mode: sum(row["completed"] for row in rows if row["mode"] == mode)
                          for mode in ("qa", "original")}
                invalid = sum(row["invalid"] for row in rows)
                remaining = sum(row["requested"] - row["completed"] for row in rows)
                print(f"{profile.policy.model:30s} {counts['qa']:9d} {counts['original']:9d} "
                      f"{invalid:8d} {remaining:10d}")
            for blocked in status["blocked"]:
                print(f"Blocked {blocked['model']}: {blocked['error']}")
            return 0
        if args.command == "retry":
            profile = next((p for p in campaign.profiles if p.policy.model == args.model), None)
            if profile is None:
                raise ValueError(f"model is not configured: {args.model}")
            reset = campaign.retry(profile)
            print(f"Resumed {args.model}; reset {reset} seed retry budgets")
            return 0
        return campaign.run(args.node, args.gpus)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
