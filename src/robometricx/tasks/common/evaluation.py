"""Simulator-independent task evaluation result values."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

from .answers import AnswerField, AnswerUnit
from .placement import PlacementContext
from .layout import TaskLayout

type EvaluatorObservation = Mapping[str, Tensor]
type BatchedEvaluatorObservation = Mapping[str, Tensor]


@dataclass(frozen=True, slots=True)
class ObjectPositions:
    """Environment-frame positions of the named rigid objects."""

    object_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ObjectOrientations:
    """Environment-frame XYZW orientations of the named rigid objects."""

    object_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ObjectContactForces:
    """Environment-frame normal forces on each object from the ordered contact partners."""

    object_names: tuple[str, ...]
    contact_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FixedPositions:
    """Task-provided environment-frame reference positions."""

    positions_env_m: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True, slots=True)
class JointPositions:
    asset_name: str
    joint_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LayoutParameters:
    parameter_names: tuple[str, ...]
    dtype: torch.dtype = torch.float32


type ObservationSource = ObjectPositions | ObjectOrientations | ObjectContactForces | FixedPositions | JointPositions | LayoutParameters


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Success, progress, and diagnostics for one environment."""

    success: bool
    progress: float
    metrics: Mapping[str, float] = field(default_factory=dict)
    failure_reason: str | None = None
    hard_constraints: Mapping[str, Mapping[str, bool]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.success) is not bool:
            raise TypeError("success must be a bool")
        if not math.isfinite(self.progress) or not 0.0 <= self.progress <= 1.0:
            raise ValueError("progress must be a finite value between 0 and 1")
        if any(not name for name in self.metrics):
            raise ValueError("metric names must not be empty")
        if any(not math.isfinite(value) for value in self.metrics.values()):
            raise ValueError("metrics must contain only finite values")
        if self.success and self.failure_reason is not None:
            raise ValueError("a successful evaluation cannot have a failure reason")
        metrics = {}
        units = {unit.internal_suffix[1:]: (unit.submission_suffix[1:], unit.scale)
                 for unit in AnswerUnit if unit.internal_suffix}
        units["rad"] = ("deg", 180 / math.pi)
        for name, value in self.metrics.items():
            parts = name.split("_")
            for index, part in enumerate(parts):
                if part in units:
                    parts[index], scale = units[part]
                    value *= scale
            metrics["_".join(parts)] = round(value, 3) + 0.0
        object.__setattr__(self, "metrics", MappingProxyType(metrics))
        constraints = {}
        for object_name, indicators in self.hard_constraints.items():
            if not object_name or any(not name or type(value) is not bool for name, value in indicators.items()):
                raise ValueError("Hard constraints require named objects and boolean indicators")
            constraints[object_name] = MappingProxyType(dict(indicators))
        object.__setattr__(self, "hard_constraints", MappingProxyType(constraints))


class TaskGoal(Protocol):
    """Pure goal semantics; adapters implement observation sources."""

    def observation_sources(
        self, context: PlacementContext,
    ) -> Mapping[str, ObservationSource]: ...

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor: ...

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult: ...


@runtime_checkable
class AnswerGoal(Protocol):
    def answer_fields(self) -> tuple[str, ...]: ...

    def answer_schema(self) -> Mapping[str, AnswerField]: ...

    def evaluate_answers(
        self, layout: TaskLayout, answers: Mapping[str, float],
    ) -> EvaluationResult: ...


__all__ = [
    "BatchedEvaluatorObservation",
    "EvaluationResult",
    "EvaluatorObservation",
    "FixedPositions",
    "JointPositions",
    "LayoutParameters",
    "AnswerGoal",
    "ObjectContactForces",
    "ObjectOrientations",
    "ObjectPositions",
    "ObservationSource",
    "TaskGoal",
]
