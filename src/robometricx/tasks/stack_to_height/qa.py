"""Block-height estimation without tower construction."""

import math
from collections.abc import Mapping
from decimal import Decimal

import torch

from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation,
    EvaluationResult,
    EvaluatorObservation,
    ObjectPositions,
    ObservationSource,
)
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.placement import PlacementContext

from .task import StackToHeightGoal


class StackToHeightQAGoal(StackToHeightGoal):
    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {"positions": ObjectPositions(self.object_names)}

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            f"block_{index}_height_m": AnswerField(f"Height of block {index}.", AnswerUnit.LENGTH)
            for index in range(1, len(self.object_names) + 1)
        }

    def answer_fields(self) -> tuple[str, ...]:
        return tuple(self.answer_schema())

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        first = next(iter(observation.values()))
        return torch.zeros(first.shape[0], dtype=torch.bool, device=first.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(
            success=False, progress=0.0, metrics={"report_coverage": 0.0},
            failure_reason="No complete QA answer was submitted",
        )

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()) or any(not math.isfinite(value) for value in answers.values()):
            raise ValueError("QA requires exactly the defined finite numeric answers")
        cfg = self.config.qa
        order = sorted(range(len(self.object_names)),
                       key=lambda index: layout.assets[self.object_names[index]].position_m[:2])
        metrics = {}
        errors = []
        passes = []
        for rank, index in enumerate(order, start=1):
            prefix = f"block_{rank}_height"
            estimate_m = answers[f"{prefix}_m"]
            truth_m = round(self.object_sizes_m[index][2] * 100) / 100
            signed_error_m = float(Decimal(str(estimate_m)) - Decimal(str(truth_m)))
            error_m = abs(signed_error_m)
            passed = estimate_m > 0 and error_m <= cfg.height_tolerance_m
            errors.append(signed_error_m)
            passes.append(passed)
            metrics.update({
                f"{prefix}_estimated_m": estimate_m, f"{prefix}_true_m": truth_m,
                f"{prefix}_signed_error_m": signed_error_m, f"{prefix}_error_m": error_m,
                f"{prefix}_passed": float(passed),
            })
        correct = sum(passes)
        metrics.update(
            report_coverage=1.0,
            height_mae_m=sum(abs(error) / len(order) for error in errors),
            height_bias_m=sum(error / len(order) for error in errors),
            within_tolerance_count=float(correct), required_group_count=float(len(order)),
        )
        success = correct == len(order)
        return EvaluationResult(
            success=success, progress=correct / len(order), metrics=metrics,
            failure_reason=None if success else "Height estimates exceed tolerance",
        )
