"""Placement and square-metre estimation goals for tableware area selection."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectOrientations, ObjectPositions, ObservationSource,
)
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.selection_region import SelectionRegion


@dataclass(frozen=True, slots=True)
class AreaSelectGoal(SelectionRegion):
    object_areas_m2: tuple[float, ...]

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions_env_m": ObjectPositions(self.object_names),
            "orientations_env_xyzw": ObjectOrientations(self.object_names),
            "target_area_m2": LayoutParameters(("target_area_m2",), dtype=torch.float64),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        region = self.measure_region(observation, observation["target_area_m2"], self.object_areas_m2)
        return {
            "success": region.valid & region.target_inside & region.target_upward & (region.wrong_object_count == 0),
            "inside": region.inside,
            "area_errors_m2": region.property_errors,
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not value.isfinite().all() for value in observation.values()):
            return EvaluationResult(success=False, progress=0.0, failure_reason="Non-finite object observation")
        values = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        success = bool(values["success"][0])
        selected = values["inside"][0].nonzero().flatten()
        metrics = ({"area_error_m2": float(values["area_errors_m2"][0, selected.item()])}
                   if selected.numel() == 1 else {})
        return EvaluationResult(
            success=success, progress=float(success),
            metrics=metrics,
            failure_reason=None if success else "Target containment, upward orientation, or distractor exclusion is not satisfied",
        )


@dataclass(frozen=True, slots=True)
class AreaEstimationGoal:
    object_names: tuple[str, ...]
    object_areas_m2: tuple[float, ...]
    absolute_error_tolerance_m2: float

    def answer_fields(self) -> tuple[str, ...]:
        return tuple(f"item_{index + 1}" for index in range(len(self.object_names)))

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            field: AnswerField(f"Outer silhouette area, including the rim, of item {index}.", AnswerUnit.AREA)
            for index, field in enumerate(self.answer_fields(), start=1)
        }

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {"positions_env_m": ObjectPositions(self.object_names)}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return torch.zeros(observation["positions_env_m"].shape[0], dtype=torch.bool,
                           device=observation["positions_env_m"].device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0, metrics={"report_coverage": 0.0},
                                failure_reason="No area estimates submitted")

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        fields = self.answer_fields()
        if set(answers) != set(fields):
            raise ValueError("Submit exactly one area estimate for each candidate")
        ordered = sorted(zip(self.object_names, self.object_areas_m2, strict=True),
                         key=lambda item: layout.assets[item[0]].position_m[:2])
        metrics = {"report_coverage": 1.0}
        errors_m2 = []
        for field, (_, area_m2) in zip(fields, ordered, strict=True):
            estimate_m2 = answers[field]
            if not math.isfinite(estimate_m2) or estimate_m2 < 0:
                raise ValueError("Area estimates must be finite and non-negative")
            signed_error_m2 = estimate_m2 - area_m2
            error_m2 = abs(signed_error_m2)
            errors_m2.append(error_m2)
            metrics.update({
                f"{field}_estimated_area_m2": estimate_m2,
                f"{field}_true_area_m2": area_m2,
                f"{field}_signed_error_m2": signed_error_m2,
                f"{field}_absolute_error_m2": error_m2,
            })
        correct_count = sum(error_m2 <= self.absolute_error_tolerance_m2 + 1e-12 for error_m2 in errors_m2)
        success = correct_count == len(fields)
        metrics.update({
            "mean_absolute_error_m2": sum(errors_m2) / len(fields),
            "maximum_absolute_error_m2": max(errors_m2),
            "within_tolerance_count": float(correct_count),
        })
        return EvaluationResult(success=success, progress=correct_count / len(fields), metrics=metrics,
                                failure_reason=None if success else "Estimates exceed the absolute error tolerance")
