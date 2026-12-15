import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from robometricx.config.base import FrozenModel, PositiveFloat, Position3
from robometricx.skills.geometry import rotate_vector_xyzw
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    JointPositions, ObservationSource,
)
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.placement import PlacementContext


class DrawerQaConfig(FrozenModel):
    direction_tolerance_deg: PositiveFloat


@dataclass(frozen=True, slots=True)
class DrawerInitialStateGoal:
    asset_name: str
    joint_name: str
    outward_direction_base: Position3
    config: DrawerQaConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {'distance_m': JointPositions(self.asset_name, (self.joint_name,))}

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        distance = observation['distance_m']
        return torch.zeros(distance.shape[0], dtype=torch.bool, device=distance.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0,
                                failure_reason='No initial drawer state submitted')

    def answer_fields(self) -> tuple[str, ...]:
        return tuple(f'pull_direction_{axis}_env' for axis in 'xyz')

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            **{f'pull_direction_{axis}_env': AnswerField(
                f'{axis.upper()} component of the outward unit direction in the environment frame.', AnswerUnit.UNITLESS,
            )
               for axis in 'xyz'},
        }

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()) or any(
                type(value) not in (int, float) or not math.isfinite(value) for value in answers.values()):
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason='Submit three finite direction components')
        placement = layout.assets[self.asset_name]
        outward_direction_env = rotate_vector_xyzw(placement.orientation_xyzw, self.outward_direction_base)
        estimated_direction_env = tuple(answers[f'pull_direction_{axis}_env'] for axis in 'xyz')
        norm = math.hypot(*estimated_direction_env)
        if not math.isfinite(norm) or norm == 0:
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason='Pull direction must be nonzero and finite')
        dot = sum(a / norm * b for a, b in zip(estimated_direction_env, outward_direction_env, strict=True))
        direction_error_deg = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        success = direction_error_deg <= self.config.direction_tolerance_deg
        return EvaluationResult(success=success, progress=float(success), metrics={
            'direction_error_deg': direction_error_deg,
            **{f'true_pull_direction_{axis}_env': value for axis, value in zip('xyz', outward_direction_env, strict=True)},
            **{f'estimated_{name}': value for name, value in answers.items()},
        }, failure_reason=None if success else 'Pull direction exceeds tolerance')
