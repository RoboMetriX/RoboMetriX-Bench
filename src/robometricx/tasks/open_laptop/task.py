"""Open a fixed-base laptop to an absolute hinge angle or report its initial state."""

import math
import random
from dataclasses import dataclass
from collections.abc import Mapping
from typing import Self

import torch
from pydantic import model_validator

from robometricx.config.base import FiniteFloat, NonNegativeInt, PositiveFloat, PositiveInt
from robometricx.skills.geometry import compose_pose, quaternion_xyzw_from_rpy, rotate_vector_xyzw
from robometricx.skills.models import Pose
from robometricx.tasks.common.articulated_object import ArticulatedObjects
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    JointPositions, LayoutParameters, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid


class OpenLaptopTaskConfig(TaskConfig):
    initial_angle_range_deg: tuple[NonNegativeInt, NonNegativeInt]
    target_angle_range_deg: tuple[PositiveInt, PositiveInt]
    laptop_center_x_range_env_m: tuple[FiniteFloat, FiniteFloat]
    laptop_center_y_range_env_m: tuple[FiniteFloat, FiniteFloat]
    angle_tolerance_deg: PositiveFloat
    qa_position_tolerance_m: PositiveFloat
    qa_angle_tolerance_deg: PositiveFloat

    @model_validator(mode='after')
    def validate_angles(self) -> Self:
        lower, upper = self.target_angle_range_deg
        initial_lower, initial_upper = self.initial_angle_range_deg
        if not 0 <= initial_lower <= initial_upper < lower <= upper < 180:
            raise ValueError('Initial and target ranges must be ordered with every target above every initial angle')
        if lower-initial_upper <= self.angle_tolerance_deg:
            raise ValueError('Required opening must exceed the success tolerance')
        if any(lo > hi for lo, hi in (self.laptop_center_x_range_env_m, self.laptop_center_y_range_env_m)):
            raise ValueError('Laptop position ranges must be ordered')
        if self.layout.spawn_clearance_m != 0:
            raise ValueError('The fixed laptop base must sit directly on the tabletop')
        return self


@dataclass(frozen=True, slots=True)
class OpenLaptopGoal:
    asset_name: str
    joint_name: str
    config: OpenLaptopTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {'joint_state': JointPositions(self.asset_name, (self.joint_name,)),
                'target_angle_deg': LayoutParameters(('target_angle_deg',))}

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        joint_state = observation['joint_state']
        target = observation['target_angle_deg']
        error = (joint_state - torch.deg2rad(target)).abs()
        return (torch.isfinite(joint_state) & torch.isfinite(target)
                & (error <= math.radians(self.config.angle_tolerance_deg)
                   + torch.finfo(joint_state.dtype).eps)).all(dim=1)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not torch.isfinite(value).all() for value in observation.values()):
            return EvaluationResult(success=False, progress=0.0, failure_reason='Non-finite hinge state or target')
        angle = math.degrees(observation['joint_state'].item())
        target = observation['target_angle_deg'].item()
        error = abs(angle - target)
        success = bool(self.check_success({k: v.unsqueeze(0) for k, v in observation.items()})[0])
        return EvaluationResult(
            success=success, progress=float(success),
            metrics={'opening_angle_deg': angle, 'target_angle_deg': target, 'angle_error_deg': error},
            failure_reason=None if success else 'Screen opening angle is outside the target tolerance')


@dataclass(frozen=True, slots=True)
class LaptopInitialStateGoal:
    asset_name: str
    joint_name: str
    hinge_pose_base: Pose
    config: OpenLaptopTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {'joint_state': JointPositions(self.asset_name, (self.joint_name,))}

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        state = observation['joint_state']
        return torch.zeros(state.shape[0], dtype=torch.bool, device=state.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0, failure_reason='No initial hinge state submitted')

    def answer_fields(self) -> tuple[str, ...]:
        return ('hinge_y_env_m', 'initial_angle_deg')

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            'hinge_y_env_m': AnswerField('Initial hinge center Y coordinate in the environment frame.', AnswerUnit.LENGTH),
            'initial_angle_deg': AnswerField(
                'Initial screen opening angle relative to the base; closed=0, upright=90.', AnswerUnit.ANGLE,
            ),
        }

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()) or any(
                type(value) not in (int, float) or not math.isfinite(value) for value in answers.values()):
            return EvaluationResult(success=False, progress=0.0, failure_reason='Submit both finite initial-state answers')
        placement = layout.assets[self.asset_name]
        hinge_position_env_m = compose_pose(Pose(placement.position_m, placement.orientation_xyzw), self.hinge_pose_base).position_m
        initial = math.degrees(layout.joint_state[self.asset_name][self.joint_name])
        position_error = abs(answers['hinge_y_env_m'] - hinge_position_env_m[1])
        angle_error = abs(answers['initial_angle_deg'] - initial)
        success = (position_error <= self.config.qa_position_tolerance_m + 1e-12
                   and angle_error <= self.config.qa_angle_tolerance_deg + 1e-12)
        return EvaluationResult(success=success, progress=float(success),
            metrics={'hinge_y_error_m': position_error, 'initial_angle_error_deg': angle_error,
                     'estimated_hinge_y_env_m': answers['hinge_y_env_m'],
                     'true_hinge_y_env_m': hinge_position_env_m[1],
                     'estimated_initial_angle_deg': answers['initial_angle_deg'], 'true_initial_angle_deg': initial},
            failure_reason=None if success else 'Initial hinge coordinate or opening angle exceeds tolerance')


class OpenLaptopTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        return {}

    config: OpenLaptopTaskConfig
    objects: ArticulatedObjects
    goal: OpenLaptopGoal | LaptopInitialStateGoal

    def __init__(self, config: OpenLaptopTaskConfig, objects: ArticulatedObjects) -> None:
        if len(objects.assets) != 1:
            raise ValueError('Laptop opening requires one articulation')
        name = next(iter(objects.assets))
        metadata = objects.metadata[name]
        if len(metadata.joints) != 1:
            raise ValueError('Laptop opening requires one movable hinge')
        joint_name, joint = next(iter(metadata.joints.items()))
        if (joint.joint_type != 'revolute' or joint.driven or joint.body_name != metadata.moving_body_name
                or rotate_vector_xyzw(joint.joint_pose_base.orientation_xyzw, joint.axis_joint) != (1.0, 0.0, 0.0)):
            raise ValueError('Laptop opening requires a passive +X screen hinge')
        if not joint.joint_limits[0] <= 0 < math.radians(config.target_angle_range_deg[1]) <= joint.joint_limits[1]:
            raise ValueError('Hinge limits must support opening from zero to every configured target')
        goal = (LaptopInitialStateGoal(name, joint_name, joint.joint_pose_base, config)
                if config.evaluation.mode == EvaluationMode.QA else OpenLaptopGoal(name, joint_name, config))
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a non-negative integer')
        rng = random.Random(seed)
        initial = rng.randint(*self.config.initial_angle_range_deg)
        target = rng.randint(*self.config.target_angle_range_deg)
        layout = TaskLayout(
            task_id=self.task_id, seed=seed,
            assets={self.goal.asset_name: AssetPlacement(
                position_m=(rng.uniform(*self.config.laptop_center_x_range_env_m),
                            rng.uniform(*self.config.laptop_center_y_range_env_m), context.table_top_z_m),
                orientation_xyzw=(0.0, 0.0, 1.0, 0.0))},
            joint_state={self.goal.asset_name: {self.goal.joint_name: math.radians(initial)}},
            parameters={'target_angle_deg': target, 'initial_angle_deg': initial})
        self.validate_layout(context, layout)
        return layout

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        placement = layout.assets[self.goal.asset_name]
        for value, (lower, upper) in zip(placement.position_m[:2],
                (self.config.laptop_center_x_range_env_m, self.config.laptop_center_y_range_env_m), strict=True):
            if not lower <= value <= upper:
                raise ValueError('Laptop center must lie in its configured range')
        if placement.orientation_xyzw != (0.0, 0.0, 1.0, 0.0):
            raise ValueError('The laptop free edge must face the robot bases along -Y')
        if set(layout.parameters) != {'target_angle_deg', 'initial_angle_deg'}:
            raise ValueError('Layout must specify initial_angle_deg and target_angle_deg')
        for name, bounds in (('initial_angle_deg', self.config.initial_angle_range_deg),
                             ('target_angle_deg', self.config.target_angle_range_deg)):
            angle = layout.parameters[name]
            if not angle.is_integer() or not bounds[0] <= angle <= bounds[1]:
                raise ValueError(f'{name} must be an integer in its configured range')
        if layout.joint_state != {self.goal.asset_name: {self.goal.joint_name: math.radians(layout.parameters['initial_angle_deg'])}}:
            raise ValueError('Initial hinge state must match the layout angle')

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        placement = layout.assets[self.goal.asset_name]
        if not math.isclose(placement.position_m[2], context.table_top_z_m, abs_tol=1e-9):
            raise ValueError('Laptop base must rest on the tabletop')
        for axis, bounds in enumerate((context.x_range_m, context.y_range_m)):
            center = placement.position_m[axis]
            half_size = self.metadata[self.goal.asset_name].size[axis] / 2
            table_center = context.table.position_m[axis]
            table_half_size = context.table.size_m[axis] / 2
            if not bounds[0] <= center <= bounds[1]:
                raise ValueError('Laptop center must lie inside the robot placement area')
            if not table_center-table_half_size <= center-half_size < center+half_size <= table_center+table_half_size:
                raise ValueError('Laptop footprint must fit on the tabletop')

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(target_angle_deg=AnswerUnit.ANGLE.format(layout.parameters["target_angle_deg"]),
                                       tolerance_deg=AnswerUnit.ANGLE.format(self.config.angle_tolerance_deg),
                                       qa_position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa_position_tolerance_m),
                                       qa_angle_tolerance_deg=AnswerUnit.ANGLE.format(self.config.qa_angle_tolerance_deg))

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        if self.config.evaluation.mode != EvaluationMode.VISUAL_ASSISTED:
            return TaskVisuals()
        joint = self.metadata[self.goal.asset_name].joints[self.goal.joint_name]
        placement = layout.assets[self.goal.asset_name]
        hinge_pose_env = compose_pose(Pose(placement.position_m, placement.orientation_xyzw), joint.joint_pose_base)
        half_width = self.metadata[self.goal.asset_name].size[0] / 2
        ticks = []
        segments = (((0, 1), (1, 1)), ((1, 1), (1, .5)), ((1, .5), (1, 0)),
                    ((0, 0), (1, 0)), ((0, .5), (0, 0)), ((0, 1), (0, .5)), ((0, .5), (1, .5)))
        digits = ('012345', '12', '01643', '01236', '5612', '05623', '054326', '012', '0123456', '012356')
        for side in (-1, 1):
            for angle in range(0, 151, 5):
                radians = math.radians(angle)
                radius = 0.21
                tick_pose_env = compose_pose(hinge_pose_env, Pose(
                    (side*(half_width+0.008), radius*math.cos(radians), radius*math.sin(radians)),
                    quaternion_xyzw_from_rpy(radians, 0, 0)))
                ticks.append(VisualCuboid(
                    position_env_m=tick_pose_env.position_m,
                    size_m=(0.001, 0.018 if angle % 30 == 0 else 0.008, 0.001),
                    orientation_env_xyzw=tick_pose_env.orientation_xyzw,
                    color_rgb=(0.9, 0.03, 0.02) if angle == 0 else (0.02, 0.7, 0.18)))
                if angle % 30 == 0:
                    label = str(angle)
                    height, width, advance = 0.014, 0.007, 0.010
                    label_y = 0.24 * math.cos(radians)
                    label_z = 0.24 * math.sin(radians)
                    for index, digit in enumerate(label):
                        for segment in digits[int(digit)]:
                            start, end = segments[int(segment)]
                            y0 = label_y + side * ((index - (len(label)-1)/2) * advance + (start[0]-.5)*width)
                            y1 = label_y + side * ((index - (len(label)-1)/2) * advance + (end[0]-.5)*width)
                            z0, z1 = label_z+(start[1]-.5)*height, label_z+(end[1]-.5)*height
                            pose_env = compose_pose(hinge_pose_env, Pose(
                                (side*(half_width+0.008), (y0+y1)/2, (z0+z1)/2),
                                quaternion_xyzw_from_rpy(math.atan2(z1-z0, y1-y0), 0, 0)))
                            ticks.append(VisualCuboid(
                                position_env_m=pose_env.position_m,
                                size_m=(0.001, math.hypot(y1-y0, z1-z0), 0.0015),
                                orientation_env_xyzw=pose_env.orientation_xyzw,
                                color_rgb=(0.02, 0.7, 0.18)))
        return TaskVisuals(assistance_cuboids=tuple(ticks))
