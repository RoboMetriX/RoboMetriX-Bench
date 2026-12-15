import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from robometricx.skills.geometry import compose_pose, rotate_vector_xyzw
from robometricx.skills.models import Pose
from robometricx.tasks.common.articulated_object import ArticulatedJointMetadata
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation
from robometricx.tasks.common.layout import TaskLayout

from .task import SlideBlockGoal
from .geometry import RailGeometry


@dataclass(frozen=True, slots=True)
class SlideBlockQAGoal(SlideBlockGoal):
    joint: ArticulatedJointMetadata
    geometry: RailGeometry

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            **{f'direction_{axis}': AnswerField(
                f'Environment {axis.upper()} component of the unit vector toward the blue stop.', AnswerUnit.UNITLESS,
            )
               for axis in 'xyz'},
            **{f'initial_{axis}_m': AnswerField(
                f'Initial top-face center environment {axis.upper()} coordinate.', AnswerUnit.LENGTH,
            )
               for axis in 'xyz'},
        }

    def answer_fields(self) -> tuple[str, ...]:
        return tuple(self.answer_schema())

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        first = observation['distance_m']
        return torch.zeros(first.shape[0], dtype=torch.bool, device=first.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(False, 0.0, {
            'report_coverage': 0.0,
            **{f'q{i}_passed': 0.0 for i in range(1, 3)},
        }, 'No complete QA answer was submitted')

    def reference_answers(self, layout: TaskLayout) -> dict[str, float]:
        placement = layout.assets[self.asset_name]
        rail_pose_env = Pose(placement.position_m, placement.orientation_xyzw)
        joint_pose_env = compose_pose(rail_pose_env, self.joint.joint_pose_base)
        q_initial_m = layout.parameters['initial_distance_m']
        carriage_pose_env = compose_pose(joint_pose_env, compose_pose(
            Pose(tuple(q_initial_m * v for v in self.joint.axis_joint), (0, 0, 0, 1)),
            self.joint.body_pose_joint,
        ))
        reference_env_m = compose_pose(carriage_pose_env, Pose(self.geometry.reference_point_carriage_m, (0, 0, 0, 1))).position_m
        axis_env = rotate_vector_xyzw(joint_pose_env.orientation_xyzw, self.joint.axis_joint)
        return {
            **{f'direction_{axis}': -value for axis, value in zip('xyz', axis_env)},
            **{f'initial_{axis}_m': value for axis, value in zip('xyz', reference_env_m)},
        }

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()) or any(not math.isfinite(v) for v in answers.values()):
            raise ValueError('Submit all direction and initial-position components as finite numbers')
        truth = self.reference_answers(layout)
        vector = tuple(answers[f'direction_{axis}'] for axis in 'xyz')
        scale = max(map(abs, vector))
        angle_deg = 180.0
        if scale:
            scaled = tuple(v / scale for v in vector)
            length = math.hypot(*scaled)
            cosine = sum(v / length * truth[f'direction_{axis}'] for axis, v in zip('xyz', scaled))
            angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            if math.isclose(cosine, 1.0, rel_tol=0.0, abs_tol=4 * sys.float_info.epsilon):
                angle_deg = 0.0
        fields = tuple(f'initial_{axis}_m' for axis in 'xyz')
        error_m = min(math.dist([answers[f] for f in fields], [truth[f] for f in fields]), sys.float_info.max)
        qa = self.config.qa
        passes = (bool(scale) and angle_deg <= qa.angle_tolerance_deg + 1e-10,
                  error_m <= (qa.tolerance_mm + qa.numeric_epsilon_mm) / 1000)
        metrics = {'report_coverage': 1.0, 'q1_error_deg': angle_deg, 'q2_error_m': error_m,
                   'q1_passed': float(passes[0]), 'q2_passed': float(passes[1])}
        metrics.update({f'{key}_true': value for key, value in truth.items()})
        metrics.update({f'{key}_estimated': value for key, value in answers.items()})
        success = all(passes)
        return EvaluationResult(success, sum(passes) / len(passes), metrics,
                                None if success else 'One or more QA measurements exceed tolerance')
