"""Numeric answers checked against their ground-truth tolerances."""

import math
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import torch

from robometricx.config.base import FrozenModel, NonNegativeFloat

from .answers import AnswerField
from .evaluation import BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation
from .layout import TaskLayout


class QAToleranceConfig(FrozenModel):
    numeric_epsilon_m: NonNegativeFloat

    def within_tolerance(self, error_m: float, tolerance_m: float) -> bool:
        return error_m <= tolerance_m + self.numeric_epsilon_m


@dataclass(frozen=True, slots=True)
class MeasuredAnswer:
    name: str
    passed: bool
    metrics: Mapping[str, float]


class NumericAnswerGoal(ABC):
    @property
    @abstractmethod
    def tolerance_config(self) -> QAToleranceConfig: ...

    @abstractmethod
    def answer_schema(self) -> Mapping[str, AnswerField]: ...

    @abstractmethod
    def measured_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> tuple[MeasuredAnswer, ...]: ...

    def answer_fields(self) -> tuple[str, ...]:
        return tuple(self.answer_schema())

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        first = next(iter(observation.values()))
        return torch.zeros(first.shape[0], dtype=torch.bool, device=first.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0, metrics={'report_coverage': 0.0},
                                failure_reason='No complete QA answer was submitted')

    def measure(self, name: str, answers: Mapping[str, float],
                truth: Mapping[str, float], tolerance_m: float) -> MeasuredAnswer:
        error_m = min(math.dist(tuple(answers[field] for field in truth), tuple(truth.values())), sys.float_info.max)
        metrics = {f'{name}_error_m': error_m}
        for field, value in truth.items():
            metrics[f'{field}_estimated'] = answers[field]
            metrics[f'{field}_true'] = value
        return MeasuredAnswer(name, self.tolerance_config.within_tolerance(error_m, tolerance_m), metrics)

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()) or any(not math.isfinite(value) for value in answers.values()):
            raise ValueError('QA requires exactly the defined finite numeric answers')
        items = self.measured_answers(layout, answers)
        metrics = {'report_coverage': 1.0}
        for item in items:
            metrics.update(item.metrics)
            metrics[f'{item.name}_passed'] = float(item.passed)
        correct = sum(item.passed for item in items)
        metrics.update(within_tolerance_count=float(correct), required_group_count=float(len(items)))
        success = correct == len(items)
        return EvaluationResult(success=success, progress=correct / len(items), metrics=metrics,
                                failure_reason=None if success else 'One or more QA measurements exceed tolerance')
