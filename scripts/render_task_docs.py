"""Capture task documentation images and the exact model-facing instructions."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import traceback
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robometricx.runtime.task_run import TaskRun

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def capture(run: TaskRun, output: Path, record_path: Path, seed: int, source_commit: str, task_config: str) -> None:
    from PIL import Image

    spec, = run.episode_specs(base_seed=seed, episodes=1, max_steps=12)
    record = {
        "source_commit": source_commit,
        "task": run.task.task_id,
        "task_config": task_config,
        "mode": run.task.config.evaluation.mode.value,
        "robot": run.robot.name,
        "seed": seed,
        "instruction": run.task.instruction_for_layout(spec.layout),
        "eef_collision_notes": run.task.config.eef_collision_notes,
        "answer_schema": {
            spec.submission_name(field): spec.description
            for field, spec in run.task.goal.answer_schema().items()
        } if hasattr(run.task.goal, "answer_schema") else {},
        "layout": spec.layout.model_dump(),
        "cameras": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    with run.open_environment((spec,), num_envs=1, recording=None) as env:
        env.reset(task_layouts=(spec.layout,))
        action = env.hold_action()
        for _ in range(12):
            env.step(action)
        for _ in range(24):
            env.sim.render()
        for name in ("overhead_camera", "left_robot_camera", "right_robot_camera"):
            camera = env.scene.sensors[name]
            camera.update(0.0, force_recompute=True)
            data = camera.data
            rgb = data.output["rgb"].torch[0].cpu().numpy()[..., :3]
            Image.fromarray(rgb).save(output / f"{name}.png")
            record["cameras"][name] = {
                "shape": list(rgb.shape),
                "position_world_m": data.pos_w.torch[0].cpu().tolist(),
                "intrinsic_matrix_px": data.intrinsic_matrices.torch[0].cpu().tolist(),
            }
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    from robometricx.cli.simulation import add_simulation_arguments, run_simulation
    from robometricx.tasks.common.task import EvaluationMode
    from robometricx.tasks.registry import TASKS, load_task

    parser = argparse.ArgumentParser(description=__doc__)
    add_simulation_arguments(parser, PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--tasks", nargs="+", choices=TASKS,
                        help="Capture default task configs; omit to capture all tasks or the supplied --task-config.")
    args = parser.parse_args()
    if args.task_config is not None and args.tasks is not None:
        parser.error("Use --task with --task-config, or --tasks for default configs.")
    task_ids = args.tasks if args.tasks is not None else ([args.task] if args.task_config is not None else list(TASKS))
    commit = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True).strip()

    def collect(run: TaskRun) -> int:
        import yaml

        failed = []
        for task_id in task_ids:
            default = (args.task_config.resolve() if args.task_config is not None
                       else PROJECT_ROOT / "configs" / "tasks" / task_id / "default.yml")
            instructions = yaml.safe_load(default.read_text())["instructions"]
            modes = (args.evaluation_mode,) if args.evaluation_mode is not None else tuple(EvaluationMode)
            for mode in modes:
                config = default
                if mode.value not in instructions:
                    continue
                scene_path = Path(task_id)
                if default.stem != "default":
                    scene_path /= default.stem
                scene_path /= mode.value
                task_docs = PROJECT_ROOT / "docs/tasks" / task_id
                if args.output_dir is not None:
                    destination = args.output_dir / scene_path
                else:
                    destination = task_docs / "images" / scene_path.relative_to(task_id)
                record_path = PROJECT_ROOT / "outputs/task-doc-scenes" / scene_path / "record.json"
                print(f"CAPTURE {scene_path}", flush=True)
                try:
                    task = load_task(task_id, project_root=PROJECT_ROOT, asset_root=PROJECT_ROOT,
                                     config_path=config, evaluation_mode=mode)
                    capture(replace(run, task=task), destination, record_path, args.seed, commit,
                            str(config.relative_to(PROJECT_ROOT)))
                    print(f"SAVED {scene_path}", flush=True)
                except Exception:
                    failed.append(str(scene_path))
                    traceback.print_exc()
        print(json.dumps({"failed": failed}), flush=True)
        return int(bool(failed))

    return run_simulation(args, PROJECT_ROOT, collect)


if __name__ == "__main__":
    raise SystemExit(main())
