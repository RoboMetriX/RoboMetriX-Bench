"""Relative travel goals toward the blue end stop on a passive rail."""

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Self

import torch
from pydantic import model_validator

from robometricx.config.base import PositiveFloat
from robometricx.tasks.common.answers import AnswerUnit
from robometricx.skills.geometry import compose_pose, quaternion_xyzw_from_rpy, rotate_vector_xyzw
from robometricx.skills.models import Pose, Slide, SkillRequest, Zero
from robometricx.config.models.scene import SceneConfig
from robometricx.tasks.common.articulated_object import ArticulatedJointMetadata, ArticulatedObjects
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    JointPositions, LayoutParameters, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals

from .geometry import RailGeometry, ReferenceConfig, rail_geometry
from .ruler import RulerConfig, rail_rulers
from .scoring import QAConfig


class SlideBlockTaskConfig(TaskConfig):
    reference: ReferenceConfig
    ruler: RulerConfig
    qa: QAConfig
    target_displacement_range_m: tuple[PositiveFloat, PositiveFloat]
    end_stop_clearance_m: PositiveFloat
    position_tolerance_m: PositiveFloat

    @model_validator(mode='after')
    def _validate_ranges(self) -> Self:
        if self.target_displacement_range_m[0] > self.target_displacement_range_m[1]:
            raise ValueError('Displacement range must be ordered lower to upper')
        if self.target_displacement_range_m[0] <= self.position_tolerance_m:
            raise ValueError('Target displacement must exceed the success tolerance')
        return self


@dataclass(frozen=True, slots=True)
class SlideBlockGoal:
    asset_name: str
    joint_name: str
    config: SlideBlockTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            'distance_m': JointPositions(self.asset_name, (self.joint_name,)),
            'initial_distance_m': LayoutParameters(('initial_distance_m',)),
            'target_displacement_m': LayoutParameters(('target_displacement_m',)),
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        distance_m = observation['distance_m']
        initial_distance_m = observation['initial_distance_m']
        target_displacement_m = observation['target_displacement_m']
        if (
            distance_m.ndim != 2 or distance_m.shape[1] != 1
            or initial_distance_m.shape != distance_m.shape
            or target_displacement_m.shape != distance_m.shape
        ):
            raise ValueError('Slide block evaluator observations must have shape (num_envs, 1)')
        # Keep the inclusive boundary within the position tensor's numeric resolution.
        tolerance_m = self.config.position_tolerance_m + torch.finfo(distance_m.dtype).eps
        return (
            torch.isfinite(distance_m) & torch.isfinite(initial_distance_m)
            & torch.isfinite(target_displacement_m)
            & ((initial_distance_m - distance_m - target_displacement_m).abs() <= tolerance_m)
        ).all(dim=1)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        distance_m = float(observation['distance_m'].item())
        initial_distance_m = float(observation['initial_distance_m'].item())
        target_displacement_m = float(observation['target_displacement_m'].item())
        if not all(math.isfinite(value) for value in (distance_m, initial_distance_m, target_displacement_m)):
            return EvaluationResult(success=False, progress=0.0, failure_reason='Non-finite rail joint state')
        displacement_m = initial_distance_m - distance_m
        error_m = abs(displacement_m - target_displacement_m)
        success = bool(self.check_success({
            name: value.unsqueeze(0) for name, value in observation.items()
        })[0])
        return EvaluationResult(
            success=success, progress=1.0 if success else max(0.0, 1.0 - error_m / target_displacement_m),
            metrics={
                'distance_m': distance_m, 'initial_distance_m': initial_distance_m,
                'displacement_m': displacement_m, 'target_displacement_m': target_displacement_m,
                'position_error_m': error_m,
            },
            failure_reason=None if success else 'Carriage travel is outside the target displacement tolerance',
        )


class SlideBlockTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        return {}

    """Measure carriage travel from its episode start toward the blue end stop."""

    config: SlideBlockTaskConfig
    objects: ArticulatedObjects
    goal: SlideBlockGoal

    def __init__(self, config: SlideBlockTaskConfig, objects: ArticulatedObjects) -> None:
        if len(objects.assets) != 1:
            raise ValueError('Slide block requires exactly one rail articulation')
        asset_name = next(iter(objects.assets))
        metadata = objects.metadata[asset_name]
        if len(metadata.joints) != 1:
            raise ValueError('Slide block requires exactly one movable joint')
        joint_name, joint = next(iter(metadata.joints.items()))
        if (
            joint.joint_type != 'prismatic' or joint.driven
            or joint.body_name != metadata.moving_body_name
            or rotate_vector_xyzw(joint.joint_pose_base.orientation_xyzw, joint.axis_joint) != (1.0, 0.0, 0.0)
        ):
            raise ValueError('Slide block requires a passive +X prismatic joint on the grasped link')
        lower_m, upper_m = joint.joint_limits
        if not (0 < lower_m < upper_m and math.isfinite(upper_m)):
            raise ValueError('The rail must have a finite positive travel interval')
        goal = SlideBlockGoal(asset_name, joint_name, config)
        if config.evaluation.mode == EvaluationMode.QA:
            from .qa import SlideBlockQAGoal
            goal = SlideBlockQAGoal(asset_name, joint_name, config, joint, rail_geometry(objects, asset_name, config.reference))
        super().__init__(
            task_id=config.task, config=config,
            objects=objects, goal=goal,
        )
        self._initial_distance_range_m(config.target_displacement_range_m[1])

    @property
    def _joint(self) -> ArticulatedJointMetadata:
        return self.objects.metadata[self.goal.asset_name].joints[self.goal.joint_name]

    @cached_property
    def _geometry(self) -> RailGeometry:
        return rail_geometry(self.objects, self.goal.asset_name, self.config.reference)

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        if self.config.evaluation.mode != EvaluationMode.VISUAL_ASSISTED:
            return TaskVisuals()
        placement = layout.assets[self.goal.asset_name]
        return TaskVisuals(assistance_cuboids=rail_rulers(
            Pose(placement.position_m, placement.orientation_xyzw), self._geometry, self.config.ruler,
        ))

    def _initial_distance_range_m(self, target_displacement_m: float) -> tuple[float, float]:
        lower_m, upper_m = self._joint.joint_limits
        clearance_m = self.config.end_stop_clearance_m
        remaining_travel_m = upper_m - lower_m - 2 * clearance_m - target_displacement_m
        if remaining_travel_m < 0:
            raise ValueError('Target displacements must fit between the rail end-stop clearances')
        maximum_initial_distance_m = upper_m - clearance_m
        return maximum_initial_distance_m - remaining_travel_m, maximum_initial_distance_m

    def expert(self, scene: SceneConfig, layout: TaskLayout) -> Iterator[SkillRequest]:
        asset_name = self.goal.asset_name
        joint = self._joint
        rail_pose_env = Pose(
            layout.assets[asset_name].position_m, layout.assets[asset_name].orientation_xyzw,
        )
        joint_pose_env = compose_pose(rail_pose_env, joint.joint_pose_base)
        target_distance_m = layout.parameters['initial_distance_m'] - layout.parameters['target_displacement_m']
        target_object_pose_env = compose_pose(joint_pose_env, compose_pose(
            Pose(tuple(component * target_distance_m for component in joint.axis_joint), (0.0, 0.0, 0.0, 1.0)),
            joint.body_pose_joint,
        ))
        yield Slide(
            object_name=asset_name, arm='auto', target_object_pose_env=target_object_pose_env,
            axis_env=rotate_vector_xyzw(joint_pose_env.orientation_xyzw, joint.axis_joint),
            position_tolerance_m=self.config.position_tolerance_m,
        )
        yield Zero('auto')

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a non-negative integer')
        rng = random.Random(seed)
        asset_name = self.goal.asset_name
        length_m, width_m, _ = self.metadata[asset_name].size
        target_displacement_m = AnswerUnit.LENGTH.quantize(rng.uniform(*self.config.target_displacement_range_m))
        initial_distance_m = rng.uniform(*self._initial_distance_range_m(target_displacement_m))
        for _ in range(self.config.layout.sampling_attempts_per_object):
            rail_yaw_env_rad = rng.uniform(-math.pi, math.pi)
            half_x_m = (length_m * abs(math.cos(rail_yaw_env_rad)) + width_m * abs(math.sin(rail_yaw_env_rad))) / 2
            half_y_m = (length_m * abs(math.sin(rail_yaw_env_rad)) + width_m * abs(math.cos(rail_yaw_env_rad))) / 2
            x_range_m = (context.x_range_m[0] + half_x_m, context.x_range_m[1] - half_x_m)
            y_range_m = (context.y_range_m[0] + half_y_m, context.y_range_m[1] - half_y_m)
            if x_range_m[0] > x_range_m[1] or y_range_m[0] > y_range_m[1]:
                continue
            layout = TaskLayout(
                task_id=self.task_id, seed=seed,
                assets={asset_name: AssetPlacement(
                    position_m=(rng.uniform(*x_range_m), rng.uniform(*y_range_m), context.table_top_z_m + self.config.layout.spawn_clearance_m),
                    orientation_xyzw=quaternion_xyzw_from_rpy(0, 0, rail_yaw_env_rad),
                )},
                joint_state={asset_name: {self.goal.joint_name: initial_distance_m}},
                parameters={
                    'initial_distance_m': initial_distance_m,
                    'target_displacement_m': target_displacement_m,
                },
            )
            self.validate_layout(context, layout)
            return layout
        raise RuntimeError(f'Could not sample a slide block layout for seed {seed}')

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        asset_name = self.goal.asset_name
        joint_name = self.goal.joint_name
        if set(layout.joint_state) != {asset_name} or set(layout.joint_state[asset_name]) != {joint_name}:
            raise ValueError('Layout must specify the rail slide joint position')
        if set(layout.parameters) != {'initial_distance_m', 'target_displacement_m'}:
            raise ValueError('Layout must specify initial_distance_m and target_displacement_m')
        initial_distance_m = layout.joint_state[asset_name][joint_name]
        target_displacement_m = layout.parameters['target_displacement_m']
        if layout.parameters['initial_distance_m'] != initial_distance_m:
            raise ValueError('Initial distance must match the layout joint state')
        if not self.config.target_displacement_range_m[0] <= target_displacement_m <= self.config.target_displacement_range_m[1]:
            raise ValueError('Target displacement is outside its configured range')
        minimum_initial_distance_m, maximum_initial_distance_m = self._initial_distance_range_m(target_displacement_m)
        if not minimum_initial_distance_m <= initial_distance_m <= maximum_initial_distance_m:
            raise ValueError('Carriage travel must stay between the rail end-stop clearances')

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        asset_name = self.goal.asset_name
        rail_pose_env = layout.assets[asset_name]
        if abs(rail_pose_env.orientation_xyzw[0]) > 1e-9 or abs(rail_pose_env.orientation_xyzw[1]) > 1e-9:
            raise ValueError('Rail placement must have a yaw-only orientation')
        rail_yaw_env_rad = 2 * math.atan2(rail_pose_env.orientation_xyzw[2], rail_pose_env.orientation_xyzw[3])
        length_m, width_m, _ = self.metadata[asset_name].size
        half_extents_env_m = (
            (length_m * abs(math.cos(rail_yaw_env_rad)) + width_m * abs(math.sin(rail_yaw_env_rad))) / 2,
            (length_m * abs(math.sin(rail_yaw_env_rad)) + width_m * abs(math.cos(rail_yaw_env_rad))) / 2,
        )
        for axis, bounds_m in enumerate([context.x_range_m, context.y_range_m]):
            minimum_env_m = rail_pose_env.position_m[axis] - half_extents_env_m[axis]
            maximum_env_m = rail_pose_env.position_m[axis] + half_extents_env_m[axis]
            if not bounds_m[0] <= minimum_env_m <= maximum_env_m <= bounds_m[1]:
                raise ValueError('Rail footprint exceeds the robot placement area')
        if not math.isclose(
            rail_pose_env.position_m[2],
            context.table_top_z_m + self.config.layout.spawn_clearance_m, abs_tol=1e-9,
        ):
            raise ValueError('The rail bottom must lie at its tabletop spawn height')

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            target_displacement_cm=AnswerUnit.LENGTH.format(layout.parameters["target_displacement_m"]),
            tolerance_cm=AnswerUnit.LENGTH.format(self.config.position_tolerance_m),
            qa_direction_tolerance_deg=AnswerUnit.ANGLE.format(self.config.qa.angle_tolerance_deg),
            qa_position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa.tolerance_mm / 1000),
        )
