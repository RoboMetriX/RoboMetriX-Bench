"""Evaluate the project-local Direct EEF Agent in RoboMetricX."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main(project_root: Path | None = None) -> int:
    root = project_root or Path(os.environ.get("ROBOMETRICX_PROJECT_ROOT", Path.cwd())).expanduser().resolve()
    from robometricx.cli.policy_evaluation import PolicyEvaluation, add_evaluation_arguments, evaluation_policy
    from robometricx.cli.simulation import add_simulation_arguments, positive_int

    parser = argparse.ArgumentParser(description=__doc__)
    add_simulation_arguments(parser, root)
    add_evaluation_arguments(parser, root)
    parser.add_argument("--layouts", type=Path, help="Per-task JSON mapping seed to the layout to evaluate.")
    parser.add_argument("--num-envs", type=positive_int, default=1)
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Run directory; existing results and recordings are overwritten.",
    )
    args = parser.parse_args()
    if args.num_envs != 1:
        parser.error("Direct EEF Agent requires --num-envs 1")

    return PolicyEvaluation(args, root, evaluation_policy(args)).run()


if __name__ == "__main__":
    raise SystemExit(main())
