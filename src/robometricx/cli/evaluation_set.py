"""Portable task definitions and sampled cases for benchmark comparisons."""

import subprocess
from pathlib import Path
from typing import Self

import yaml
from pydantic import ValidationError, model_validator

from robometricx.config.base import FrozenModel, Name, NonNegativeInt, PositiveInt
from robometricx.config.models.camera import CameraConfig
from robometricx.config.models.scene import SceneConfig
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.registry import TASKS


def project_revision(project: Path) -> str:
    return subprocess.check_output(["git", "-C", str(project), "rev-parse", "HEAD"], text=True).strip()


def task_inputs(project: Path, task: str) -> tuple[dict, dict]:
    directory = project / "configs/tasks" / task
    config = yaml.safe_load((directory / "default.yml").read_text())
    objects = yaml.safe_load((directory / config["object_set"]).read_text())
    return {**config, "object_set": "objects.json"}, objects


class TaskCases(FrozenModel):
    config: dict
    objects: dict
    layouts: dict[int, TaskLayout]


class EvaluationSet(FrozenModel):
    revision: Name
    reference_robot: Name
    scene: SceneConfig
    camera: CameraConfig
    base_seed: NonNegativeInt
    episodes_per_task: PositiveInt
    tasks: dict[str, TaskCases]

    @classmethod
    def load(cls, path: Path) -> Self:
        dataset = cls.model_validate_json(path.read_bytes())
        for name, cases in dataset.tasks.items():
            config_type, _, objects_type, _ = TASKS[name]
            try:
                config_type.model_validate(cases.config)
                assets = {obj.name for obj in objects_type.model_validate(cases.objects).objects}
            except ValidationError as error:
                raise ValueError(f"{name}: incompatible task definition from {dataset.revision}: {error}") from error
            for seed, layout in cases.layouts.items():
                if layout.assets.keys() != assets:
                    raise ValueError(f"{name} seed {seed}: layout assets do not match the object set")
        return dataset

    @model_validator(mode="after")
    def validate_cases(self) -> Self:
        if not self.tasks:
            raise ValueError("evaluation set must contain at least one task")
        unknown = self.tasks.keys() - TASKS.keys()
        if unknown:
            raise ValueError(f"unknown evaluation set tasks: {sorted(unknown)}")
        seeds = set(range(self.base_seed, self.base_seed + self.episodes_per_task))
        for name, cases in self.tasks.items():
            if cases.config.get("task") != name or cases.config.get("object_set") != "objects.json":
                raise ValueError(f"{name}: task config must identify this task and reference objects.json")
            if cases.layouts.keys() != seeds:
                raise ValueError(f"{name}: expected seeds {self.base_seed}–{self.base_seed + self.episodes_per_task - 1}")
            for seed, layout in cases.layouts.items():
                if layout.task_id != name or layout.seed != seed:
                    raise ValueError(f"{name} seed {seed}: inconsistent layout task or seed")
        return self
