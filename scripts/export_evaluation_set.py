"""Export the layouts, task definitions and objects for all benchmark tasks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robometricx.cli.eef_experiment import ExperimentResults
from robometricx.cli.evaluation_set import EvaluationSet, TaskCases, project_revision, task_inputs
from robometricx.cli.simulation import SIMULATION_PROFILES, nonnegative_int, positive_int
from robometricx.config.loader import load_config
from robometricx.config.models.camera import CameraConfig
from robometricx.config.models.robot import RobotConfig
from robometricx.config.models.scene import SceneConfig
from robometricx.runtime.result_files import write_json
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.registry import TASKS, load_task


def generate(args: argparse.Namespace) -> EvaluationSet:
    robot = load_config(args.robot_config, RobotConfig, asset_root=PROJECT_ROOT)
    scene_document = yaml.safe_load(args.scene_config.read_text())
    scene_document["camera"]["profile_path"] = "camera.json"
    scene = SceneConfig.model_validate(scene_document)
    camera = load_config(args.camera_config, CameraConfig)
    context = PlacementContext.from_configs(scene, robot)
    seeds = range(args.base_seed, args.base_seed + args.episodes)
    tasks = {}
    with TemporaryDirectory() as directory:
        config_path = Path(directory) / "default.json"
        for name in sorted(TASKS):
            config, objects = task_inputs(PROJECT_ROOT, name)
            write_json(config_path, config)
            write_json(config_path.with_name("objects.json"), objects)
            task = load_task(name, project_root=PROJECT_ROOT, asset_root=PROJECT_ROOT, config_path=config_path)
            layouts = {}
            for seed in seeds:
                try:
                    layout = task.generate_layout(context, seed)
                    task.validate_layout(context, layout)
                except ValueError as error:
                    raise ValueError(f"{name} seed {seed} ({robot.name}): {error}") from error
                layouts[seed] = layout
            tasks[name] = TaskCases(config=config, objects=objects, layouts=layouts)
    return EvaluationSet(
        revision=project_revision(PROJECT_ROOT), reference_robot=robot.name, scene=scene, camera=camera,
        base_seed=seeds.start, episodes_per_task=len(seeds), tasks=tasks,
    )


def from_run(args: argparse.Namespace) -> EvaluationSet:
    root = args.experiment_dir
    manifest = json.loads((root / "experiment.json").read_text())
    configs = root / "configs"
    seeds = range(manifest["base_seed"], manifest["base_seed"] + manifest["episodes_per_task"])
    results = ExperimentResults(root, manifest)
    tasks = {}
    for name, rows in results.rows.items():
        missing = sorted(set(seeds) - rows.keys())
        if missing:
            raise ValueError(f"{name}: missing completed episodes for seeds {missing}")
        layouts = {}
        for seed in seeds:
            path = (root / rows[seed].replay).with_name("result.json")
            layouts[seed] = TaskLayout.model_validate(json.loads(path.read_text())["layout"])
        config = json.loads((configs / name / "default.json").read_text())
        if manifest["max_steps"] is not None:
            config["max_steps"] = manifest["max_steps"]
        tasks[name] = TaskCases(
            config=config,
            objects=json.loads((configs / name / "objects.json").read_text()), layouts=layouts,
        )
    source = manifest.get("evaluation_set", {"revision": manifest["revision"], "reference_robot": manifest["robot"]})
    return EvaluationSet(
        **source, scene=SceneConfig.model_validate_json((configs / "scene.json").read_bytes()),
        camera=CameraConfig.model_validate_json((configs / "camera.json").read_bytes()),
        base_seed=seeds.start, episodes_per_task=len(seeds), tasks=tasks,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    sample = commands.add_parser("generate", help="Sample a new set using the benchmark assets.")
    sample.set_defaults(export=generate)
    sample.add_argument("--base-seed", type=nonnegative_int, default=100)
    sample.add_argument("--episodes", type=positive_int, default=1, help="Number of seeds per task.")
    for name in ("robot", "scene", "camera"):
        sample.add_argument(f"--{name}-config", type=Path, default=PROJECT_ROOT / "configs" / SIMULATION_PROFILES[name])
    previous = commands.add_parser("from-run", help="Export the cases of a completed Direct EEF experiment.")
    previous.set_defaults(export=from_run)
    previous.add_argument("experiment_dir", type=Path)
    for command in (sample, previous):
        command.add_argument("--output", type=Path, required=True, help="New evaluation set JSON file.")
    args = parser.parse_args()
    try:
        dataset = args.export(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as directory:
            temporary = Path(directory) / "evaluation-set.json"
            temporary.write_text(dataset.model_dump_json(indent=2) + "\n", encoding="utf-8")
            args.output.hardlink_to(temporary)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"{len(dataset.tasks)} tasks × {dataset.episodes_per_task} seeds: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
