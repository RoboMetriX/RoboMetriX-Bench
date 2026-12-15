"""Experiment inputs, episode checkpoints, and aggregate Direct EEF results."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from itertools import chain
from pathlib import Path
from statistics import fmean

import yaml

from robometricx.cli.evaluation_set import EvaluationSet, task_inputs
from robometricx.cli.simulation import SIMULATION_PROFILES
from robometricx.runtime.episode_completion import Completion, episode_completion
from robometricx.runtime.result_files import write_json
from robometricx.tasks.common.task import DEFAULT_MAX_STEPS


def config_snapshot(
    args: argparse.Namespace, project: Path, tasks: list[str], dataset: EvaluationSet | None,
) -> dict[str, dict]:
    profiles = {}
    for name, default in SIMULATION_PROFILES.items():
        path = getattr(args, f"{name}_config")
        if dataset is not None and path is None and name in ("scene", "camera"):
            profiles[name] = getattr(dataset, name).model_dump(mode="json")
        else:
            profiles[name] = yaml.safe_load((path or project / "configs" / default).read_text())
    robot = profiles["robot"]
    if robot.get("camera") is None:
        raise ValueError("Direct EEF requires mounted robot cameras")
    curobo_path = args.robot_config.parent / robot["curobo_config_path"]
    curobo = yaml.safe_load(curobo_path.read_text())
    kinematics = curobo["kinematics"]
    kinematics["asset_root_path"] = str((curobo_path.parent / kinematics.get("asset_root_path", "")).resolve())
    robot["curobo_config_path"] = "curobo.json"
    robot["camera"]["profile_path"] = profiles["scene"]["camera"]["profile_path"] = "camera.json"
    files = {f"{name}.json": profile for name, profile in profiles.items()}
    files["curobo.json"] = curobo
    for task in tasks:
        if dataset is None:
            config, objects = task_inputs(project, task)
        else:
            cases = dataset.tasks[task]
            config, objects = cases.config, cases.objects
            files[f"{task}/layouts.json"] = {
                str(seed): layout.model_dump(mode="json") for seed, layout in cases.layouts.items()
            }
        if args.evaluation_mode is not None:
            config = {**config, "evaluation": {**config["evaluation"], "mode": args.evaluation_mode.value}}
        files[f"{task}/default.json"] = config
        files[f"{task}/objects.json"] = objects
    return files


@dataclass(frozen=True)
class EpisodeRow:
    task: str
    seed: int
    success: bool
    progress: float
    steps: int
    termination: str
    failure_reason: str | None
    wall_time_s: float
    total_tokens: int
    usage_complete: bool
    estimated_cost: float | None
    currency: str | None
    cost_complete: bool
    replay: str
    metrics: dict[str, float]
    hard_constraints: dict[str, dict[str, bool]] | None

    def csv_record(self) -> dict:
        record = asdict(self)
        for field in ("metrics", "hard_constraints"):
            record[field] = json.dumps(record[field], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return record


def constraint_stats(rows: Iterable[EpisodeRow]) -> dict:
    passed: Counter[str] = Counter()
    evaluated: Counter[str] = Counter()
    for row in rows:
        if row.hard_constraints is None:
            continue
        for indicators in row.hard_constraints.values():
            for name, satisfied in indicators.items():
                evaluated[name] += 1
                passed[name] += satisfied
    return {
        name: {"passed": passed[name], "evaluated": count, "pass_rate": passed[name] / count}
        for name, count in sorted(evaluated.items())
    }


def task_metric_stats(rows: Iterable[EpisodeRow]) -> dict:
    samples: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for name, value in row.metrics.items():
            samples[name].append(value)
    return {name: {"count": len(values), "mean": fmean(values)} for name, values in sorted(samples.items())}


class ExperimentResults:
    def __init__(self, root: Path, manifest: dict):
        self.root = root
        self.manifest = manifest
        self.seeds = range(manifest["base_seed"], manifest["base_seed"] + manifest["episodes_per_task"])
        self.record = manifest["record"]
        self.rows: dict[str, dict[int, EpisodeRow]] = {task: {} for task in sorted(manifest["tasks"])}
        self.max_steps = {
            task: manifest["max_steps"] or manifest["configs"][f"{task}/default.json"].get(
                "max_steps", DEFAULT_MAX_STEPS,
            )
            for task in self.rows
        }
        self.invalid: dict[str, dict] = {}
        self._checkpoints: dict[str, dict[Path, tuple[int, int, int]]] = {task: {} for task in self.rows}
        self.revision = 0
        self.refresh()

    def refresh(self) -> None:
        for task in self.rows:
            self.refresh_task(task)

    def refresh_task(self, task: str) -> None:
        versions = {}
        for path in chain(
            (self.root / "episodes" / task).glob("seed-*/result.json"),
            (self.root / "runs" / task).glob("*/agent/*/result.json"),
        ):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            versions[path] = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        checkpoints = self._checkpoints[task]
        if any(versions.get(path) != version for path, version in checkpoints.items()):
            checkpoints.clear()
            self.rows[task].clear()
            self.invalid = {path: item for path, item in self.invalid.items() if item["task"] != task}
            self.revision += 1
        for path in versions.keys() - checkpoints.keys():
            if self.record and path.relative_to(self.root).parts[0] == "runs":
                report = path.parents[2] / "results.json"
                if not report.exists() or json.loads(report.read_text())["status"] != "completed":
                    continue
            try:
                result = json.loads(path.read_bytes())
            except FileNotFoundError:
                continue
            self._collect_checkpoint(task, path, result)
            checkpoints[path] = versions[path]
            self.revision += 1

    def _collect_checkpoint(self, task: str, path: Path, result: dict) -> None:
        seed = result["seed"]
        replay = str(path.with_name("index.html").relative_to(self.root))
        if result["task"] != task or seed not in self.seeds or result["status"] != "completed":
            raise ValueError(f"unexpected episode checkpoint: {path}")
        completion = episode_completion(result, path.parent, self.max_steps[task])
        if completion == Completion.INVALID:
            self.invalid[str(path.relative_to(self.root))] = {
                "task": task, "seed": seed, "termination": result["termination"],
            }
            return
        if seed in self.rows[task]:
            raise ValueError(f"duplicate completed episode for {task} seed {seed}: {path}")
        evaluation = result["evaluation"]
        usage = result["usage"]
        cost = result["cost"]
        self.rows[task][seed] = EpisodeRow(
            task=task, seed=seed, success=result["success"], progress=evaluation["progress"],
            steps=result["steps"],
            termination=completion.value, failure_reason=evaluation["failure_reason"],
            wall_time_s=result["wall_time_s"], total_tokens=usage["total_tokens"],
            usage_complete=usage["complete"], estimated_cost=cost["estimated_amount"],
            currency=cost["currency"], cost_complete=cost["complete"], replay=replay,
            metrics=evaluation["metrics"], hard_constraints=evaluation.get("hard_constraints"),
        )

    @property
    def completed(self) -> int:
        return sum(len(rows) for rows in self.rows.values())

    @property
    def requested(self) -> int:
        return len(self.rows) * len(self.seeds)

    def batches(self, size: int) -> list[tuple[str, range]]:
        jobs = []
        for task, rows in self.rows.items():
            seed = self.seeds.start
            while seed < self.seeds.stop:
                start = seed
                while seed < min(start + size, self.seeds.stop) and seed not in rows:
                    seed += 1
                if seed > start:
                    jobs.append((task, range(start, seed)))
                else:
                    seed += 1
        return sorted(jobs, key=lambda job: job[1].start)

    def save(self, status: str, errors: list[str]) -> None:
        def stats(rows: Iterable[EpisodeRow], requested: int) -> dict:
            episodes = list(rows)
            successes = sum(e.success for e in episodes)
            return {
                "requested": requested, "completed": len(episodes), "success_count": successes,
                "success_rate": successes / len(episodes) if episodes else None,
                "mean_progress": fmean(e.progress for e in episodes) if episodes else None,
                "hard_constraints": constraint_stats(episodes),
            }

        episodes = [row for rows in self.rows.values() for _, row in sorted(rows.items())]
        missing_seeds = {
            task: missing for task, rows in self.rows.items()
            if (missing := [seed for seed in self.seeds if seed not in rows])
        }
        summary = {
            "status": status, **stats(episodes, self.requested),
            "tasks": {
                task: {**stats(rows.values(), len(self.seeds)), "metrics": task_metric_stats(rows.values())}
                for task, rows in self.rows.items()
            },
            "missing_seeds": missing_seeds,
            "invalid_episodes": self.invalid,
            "worker_errors": errors,
        }
        if status != "running":
            path = self.root / "episodes.csv"
            temporary = path.with_suffix(".csv.tmp")
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[field.name for field in fields(EpisodeRow)])
                writer.writeheader()
                writer.writerows(row.csv_record() for row in episodes)
            temporary.replace(path)
        write_json(self.root / "summary.json", summary)
