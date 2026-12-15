"""Arc-length manipulation and circle-geometry QA."""

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import Self

import numpy as np
from pydantic import model_validator
import torch

from robometricx.config.base import FrozenModel, PositiveFloat, PositiveInt
from robometricx.skills.geometry import compose_pose, quaternion_xyzw_from_rpy, rotate_vector_xyzw
from robometricx.skills.models import Pose
from robometricx.tasks.common.articulated_object import ArticulatedJointMetadata, ArticulatedObjects
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    JointPositions, LayoutParameters, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid


def arc_ruler(
    joint_pose_env: Pose, body_pose_joint: Pose, joint_limits_rad: tuple[float, float],
    radius_m: float, radial_offset_m: float, tick_spacing_m: float,
    label_every: int, table_top_z_m: float,
) -> tuple[VisualCuboid, ...]:
    lower, upper = joint_limits_rad
    phase_rad = math.atan2(body_pose_joint.position_m[1], body_pose_joint.position_m[0])
    ruler_radius_m = radius_m + radial_offset_m
    height_env_m = table_top_z_m + 0.001
    black = (0.02, 0.02, 0.02)

    def radial_pose_env(joint_state: float, distance_m: float) -> Pose:
        angle_rad = phase_rad + joint_state
        pose_env = compose_pose(joint_pose_env, Pose(
            (distance_m * math.cos(angle_rad), distance_m * math.sin(angle_rad), 0),
            quaternion_xyzw_from_rpy(0, 0, angle_rad),
        ))
        return Pose((*pose_env.position_m[:2], height_env_m), pose_env.orientation_xyzw)

    cuboids = []
    segments = math.ceil((upper - lower) * ruler_radius_m / (tick_spacing_m / 2))
    for index in range(segments):
        start_env_m = radial_pose_env(lower + (upper - lower) * index / segments, ruler_radius_m).position_m
        end_env_m = radial_pose_env(lower + (upper - lower) * (index + 1) / segments, ruler_radius_m).position_m
        dx_m, dy_m = end_env_m[0] - start_env_m[0], end_env_m[1] - start_env_m[1]
        cuboids.append(VisualCuboid(
            tuple((start + end) / 2 for start, end in zip(start_env_m, end_env_m, strict=True)),
            (math.hypot(dx_m, dy_m), 0.001, 0.0004),
            quaternion_xyzw_from_rpy(0, 0, math.atan2(dy_m, dx_m)), black,
        ))
    tick_count = math.floor((upper - lower) * radius_m / tick_spacing_m + 1e-9)
    for index in range(tick_count + 1):
        joint_state = lower + index * tick_spacing_m / radius_m
        pose_env = radial_pose_env(joint_state, ruler_radius_m)
        major = index % label_every == 0
        cuboids.append(VisualCuboid(pose_env.position_m, (0.018 if major else 0.009, 0.0012, 0.0004),
                                   pose_env.orientation_xyzw, black))
        if major:
            label_position_env_m = radial_pose_env(joint_state, ruler_radius_m + 0.025).position_m
            cuboids.extend(_measurement_label(f'{index * tick_spacing_m * 100:g}', label_position_env_m))
    cuboids.extend(_measurement_label("cm", radial_pose_env((lower + upper) / 2, ruler_radius_m + 0.055).position_m))
    return tuple(cuboids)


def _measurement_label(text: str, position_env_m: tuple[float, float, float]) -> list[VisualCuboid]:
    segments = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
                "5": "afgcd", "6": "afgecd", "7": "abc", "8": "abcdefg", "9": "abfgcd",
                ".": "h", "c": "ged", "m": "geic"}
    geometry = {
        "a": (0, 0.008, 0.008, 0.0015), "g": (0, 0, 0.008, 0.0015),
        "d": (0, -0.008, 0.008, 0.0015), "h": (0, -0.008, 0.002, 0.002),
        "b": (0.004, 0.004, 0.0015, 0.008), "c": (0.004, -0.004, 0.0015, 0.008),
        "f": (-0.004, 0.004, 0.0015, 0.008), "e": (-0.004, -0.004, 0.0015, 0.008),
        "i": (0, -0.004, 0.0015, 0.008),
    }
    x_env_m, y_env_m, z_env_m = position_env_m
    return [VisualCuboid((x_env_m + (index - (len(text) - 1) / 2) * 0.012 + dx, y_env_m + dy, z_env_m),
                        (width, height, 0.0004), (0, 0, 0, 1), (0.02, 0.02, 0.02))
            for index, digit in enumerate(text) for segment in segments[digit]
            for dx, dy, width, height in (geometry[segment],)]


class ArcSlideQAConfig(FrozenModel):
    center_tolerance_m: PositiveFloat
    radius_tolerance_m: PositiveFloat


class ArcSlideBlockTaskConfig(TaskConfig):
    qa: ArcSlideQAConfig
    origin_offset_limit_xy_m: tuple[PositiveFloat, PositiveFloat]
    target_displacement_range_m: tuple[PositiveFloat, PositiveFloat]
    end_stop_clearance_m: PositiveFloat
    position_tolerance_m: PositiveFloat
    measurement_tick_spacing_m: PositiveFloat
    measurement_label_every: PositiveInt
    measurement_radial_offset_m: PositiveFloat

    @model_validator(mode='after')
    def _validate_ranges(self) -> Self:
        lower, upper = self.target_displacement_range_m
        if not self.position_tolerance_m < lower <= upper:
            raise ValueError('Displacements must be ordered and exceed the success tolerance')
        return self


@dataclass(frozen=True, slots=True)
class ArcSlideBlockGoal:
    asset_name: str
    joint_name: str
    radius_m: float
    config: ArcSlideBlockTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            'joint_state': JointPositions(self.asset_name, (self.joint_name,)),
            'initial_joint_state': LayoutParameters(('initial_joint_state',)),
            'target_displacement_m': LayoutParameters(('target_displacement_m',)),
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        joint_state = observation['joint_state']
        initial_joint_state = observation['initial_joint_state']
        target_m = observation['target_displacement_m']
        if (joint_state.ndim != 2 or joint_state.shape[1] != 1
                or initial_joint_state.shape != joint_state.shape or target_m.shape != joint_state.shape):
            raise ValueError('Arc evaluator observations must have shape (num_envs, 1)')
        error_m = (self.radius_m * (initial_joint_state - joint_state) - target_m).abs()
        tolerance_m = self.config.position_tolerance_m + torch.finfo(joint_state.dtype).eps
        return (torch.isfinite(joint_state) & torch.isfinite(initial_joint_state)
                & torch.isfinite(target_m) & (error_m <= tolerance_m)).all(dim=1)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        joint_state = float(observation['joint_state'].item())
        initial_joint_state = float(observation['initial_joint_state'].item())
        target_m = float(observation['target_displacement_m'].item())
        if not all(math.isfinite(value) for value in (joint_state, initial_joint_state, target_m)):
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason='Non-finite arc joint state')
        displacement_m = self.radius_m * (initial_joint_state - joint_state)
        error_m = abs(displacement_m - target_m)
        score = 100 * max(0.0, 1 - error_m / self.config.position_tolerance_m)
        success = bool(self.check_success({name: value.unsqueeze(0) for name, value in observation.items()})[0])
        return EvaluationResult(
            success=success, progress=score / 100,
            metrics={'joint_state': joint_state, 'initial_joint_state': initial_joint_state,
                     'radius_m': self.radius_m, 'displacement_m': displacement_m,
                     'target_displacement_m': target_m, 'position_error_m': error_m},
            failure_reason=None if success else 'Carriage arc travel is outside the displacement tolerance',
        )


@dataclass(frozen=True, slots=True)
class ArcGeometryGoal:
    asset_name: str
    joint_name: str
    radius_m: float
    joint: ArticulatedJointMetadata
    config: ArcSlideQAConfig

    def answer_fields(self) -> tuple[str, ...]:
        return ('center_x_env_m', 'center_y_env_m', 'radius_m')

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            'center_x_env_m': AnswerField(
                'Circle centre X coordinate in the environment frame.', AnswerUnit.LENGTH,
            ),
            'center_y_env_m': AnswerField(
                'Circle centre Y coordinate in the environment frame.', AnswerUnit.LENGTH,
            ),
            'radius_m': AnswerField('Radius of the carriage-centre trajectory.', AnswerUnit.LENGTH),
        }

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {'joint_state': JointPositions(self.asset_name, (self.joint_name,))}

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        joint_state = observation['joint_state']
        return torch.zeros(joint_state.shape[0], dtype=torch.bool, device=joint_state.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0,
                                metrics={'report_coverage': 0.0},
                                failure_reason='No circle centre and radius submitted')

    def center_position_env_m(self, layout: TaskLayout) -> tuple[float, float, float]:
        placement = layout.assets[self.asset_name]
        joint_pose_env = compose_pose(Pose(placement.position_m, placement.orientation_xyzw),
                                      self.joint.joint_pose_base)
        return joint_pose_env.position_m

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        fields = self.answer_fields()
        if set(answers) != set(fields) or any(not math.isfinite(answers[field]) for field in fields):
            raise ValueError('Submit finite circle centre coordinates and radius')
        if answers['radius_m'] <= 0:
            raise ValueError('The trajectory radius must be positive')
        center_position_env_m = self.center_position_env_m(layout)
        estimated_center_position_env_xy_m = (answers['center_x_env_m'], answers['center_y_env_m'])
        center_error_m = math.dist(estimated_center_position_env_xy_m, center_position_env_m[:2])
        radius_error_m = abs(answers['radius_m'] - self.radius_m)
        if not math.isfinite(center_error_m):
            raise ValueError('Circle centre error must be finite')
        center_score = max(0.0, 1 - center_error_m / self.config.center_tolerance_m)
        radius_score = max(0.0, 1 - radius_error_m / self.config.radius_tolerance_m)
        score = 100 * (0.5 * center_score + 0.5 * radius_score)
        epsilon_m = torch.finfo(torch.float32).eps
        success = (center_error_m <= self.config.center_tolerance_m + epsilon_m
                   and radius_error_m <= self.config.radius_tolerance_m + epsilon_m)
        metrics = {
            'report_coverage': 1.0,
            'center_error_m': center_error_m, 'radius_error_m': radius_error_m,
            'center_tolerance_m': self.config.center_tolerance_m,
            'radius_tolerance_m': self.config.radius_tolerance_m,
            'estimated_radius_m': answers['radius_m'], 'true_radius_m': self.radius_m,
        }
        for axis, estimate, truth in zip('xy', estimated_center_position_env_xy_m, center_position_env_m[:2], strict=True):
            metrics[f'estimated_center_{axis}_env_m'] = estimate
            metrics[f'true_center_{axis}_env_m'] = truth
        return EvaluationResult(success=success, progress=score / 100, metrics=metrics,
                                failure_reason=None if success else 'Circle centre or radius error exceeds its tolerance')


class ArcSlideBlockTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        return {}

    config: ArcSlideBlockTaskConfig
    objects: ArticulatedObjects
    goal: ArcSlideBlockGoal | ArcGeometryGoal

    def __init__(self, config: ArcSlideBlockTaskConfig, objects: ArticulatedObjects) -> None:
        if len(objects.assets) != 1:
            raise ValueError('Arc slide requires one rail articulation')
        asset_name = next(iter(objects.assets))
        metadata = objects.metadata[asset_name]
        if len(metadata.joints) != 1:
            raise ValueError('Arc slide requires one movable joint')
        joint_name, joint = next(iter(metadata.joints.items()))
        axis_base = rotate_vector_xyzw(joint.joint_pose_base.orientation_xyzw, joint.axis_joint)
        if (joint.joint_type != 'revolute' or joint.driven
                or joint.body_name != metadata.moving_body_name
                or joint.axis_joint != (0.0, 0.0, 1.0)
                or math.dist(axis_base, (0, 0, 1)) > 1e-6):
            raise ValueError('Arc slide requires a passive +Z revolute joint on the grasped link')
        lower, upper = joint.joint_limits
        radius_m = math.hypot(*joint.body_pose_joint.position_m[:2])
        if not all(math.isfinite(value) for value in (lower, upper, radius_m)) or not 0 < upper - lower < math.tau or radius_m <= 0:
            raise ValueError('Arc rail requires a nonzero radius and finite limits shorter than one revolution')
        goal = (ArcGeometryGoal(asset_name, joint_name, radius_m, joint, config.qa)
                if config.evaluation.mode == EvaluationMode.QA
                else ArcSlideBlockGoal(asset_name, joint_name, radius_m, config))
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)
        self._initial_joint_state_range(config.target_displacement_range_m[1])

    @property
    def _joint(self) -> ArticulatedJointMetadata:
        return self.objects.metadata[self.goal.asset_name].joints[self.goal.joint_name]

    def _initial_joint_state_range(self, target_m: float) -> tuple[float, float]:
        lower, upper = self._joint.joint_limits
        minimum = lower + (self.config.end_stop_clearance_m + target_m) / self.goal.radius_m
        maximum = upper - self.config.end_stop_clearance_m / self.goal.radius_m
        if minimum > maximum:
            raise ValueError('Target arc travel must fit between both end-stop clearances')
        return minimum, maximum

    @cached_property
    def _swept_bounds_base_m(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        joint = self._joint
        meshes = self.objects.link_planning_meshes(self.goal.asset_name)
        points_base_m = []
        for name, mesh in meshes.items():
            corners_body_m = tuple(product(*zip(mesh.vertices_m.min(axis=0), mesh.vertices_m.max(axis=0))))
            if name != joint.body_name:
                points_base_m.extend(corners_body_m)
                continue
            lower, upper = joint.joint_limits
            for corner_body_m in corners_body_m:
                point_joint_m = compose_pose(joint.body_pose_joint, Pose(corner_body_m, (0, 0, 0, 1))).position_m
                phase = math.atan2(point_joint_m[1], point_joint_m[0])
                base_yaw = 2 * math.atan2(joint.joint_pose_base.orientation_xyzw[2], joint.joint_pose_base.orientation_xyzw[3])
                angles = [lower, upper]
                for direction in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
                    critical = direction - phase - base_yaw
                    critical += math.tau * math.ceil((lower - critical) / math.tau)
                    if critical <= upper:
                        angles.append(critical)
                for angle in angles:
                    rotated_point_joint_m = rotate_vector_xyzw(quaternion_xyzw_from_rpy(0, 0, angle), point_joint_m)
                    points_base_m.append(compose_pose(joint.joint_pose_base, Pose(rotated_point_joint_m, (0, 0, 0, 1))).position_m)
        points = np.asarray(points_base_m)
        return tuple(points.min(axis=0)), tuple(points.max(axis=0))

    def _rotated_bounds_env_m(self, yaw_rad: float) -> tuple[np.ndarray, np.ndarray]:
        corners_base_m = product(*zip(*self._swept_bounds_base_m))
        orientation_env_xyzw = quaternion_xyzw_from_rpy(0, 0, yaw_rad)
        points = np.asarray([rotate_vector_xyzw(orientation_env_xyzw, corner) for corner in corners_base_m])
        return points.min(axis=0), points.max(axis=0)

    def _origin_ranges_env_m(
        self, context: PlacementContext, minimum_env_m: np.ndarray, maximum_env_m: np.ndarray,
    ) -> tuple[tuple[float, float], ...]:
        return tuple(
            (max(bounds[0] - minimum_env_m[axis], context.table.position_m[axis] - limit_m),
             min(bounds[1] - maximum_env_m[axis], context.table.position_m[axis] + limit_m))
            for axis, (bounds, limit_m) in enumerate(zip(
                (context.x_range_m, context.y_range_m), self.config.origin_offset_limit_xy_m, strict=True,
            ))
        )

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a non-negative integer')
        rng = random.Random(seed)
        target_m = AnswerUnit.LENGTH.quantize(rng.uniform(*self.config.target_displacement_range_m))
        initial_joint_state = rng.uniform(*self._initial_joint_state_range(target_m))
        for _ in range(self.config.layout.sampling_attempts_per_object):
            yaw_rad = rng.uniform(-math.pi, math.pi)
            minimum, maximum = self._rotated_bounds_env_m(yaw_rad)
            ranges = self._origin_ranges_env_m(context, minimum, maximum)
            if any(lower > upper for lower, upper in ranges):
                continue
            placement = AssetPlacement(
                position_m=(*[rng.uniform(*bounds) for bounds in ranges],
                            context.table_top_z_m + self.config.layout.spawn_clearance_m - minimum[2]),
                orientation_xyzw=quaternion_xyzw_from_rpy(0, 0, yaw_rad),
            )
            layout = TaskLayout(
                task_id=self.task_id, seed=seed, assets={self.goal.asset_name: placement},
                joint_state={self.goal.asset_name: {self.goal.joint_name: initial_joint_state}},
                parameters={'initial_joint_state': initial_joint_state, 'target_displacement_m': target_m},
            )
            self.validate_layout(context, layout)
            return layout
        raise RuntimeError(f'Could not sample an arc slide layout for seed {seed}')

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        asset_name, joint_name = self.goal.asset_name, self.goal.joint_name
        if set(layout.joint_state) != {asset_name} or set(layout.joint_state[asset_name]) != {joint_name}:
            raise ValueError('Layout must specify the arc rail joint state')
        if set(layout.parameters) != {'initial_joint_state', 'target_displacement_m'}:
            raise ValueError('Layout must specify initial_joint_state and target_displacement_m')
        initial_joint_state = layout.joint_state[asset_name][joint_name]
        target_m = layout.parameters['target_displacement_m']
        if layout.parameters['initial_joint_state'] != initial_joint_state:
            raise ValueError('Initial joint state must match the layout joint state')
        if not self.config.target_displacement_range_m[0] <= target_m <= self.config.target_displacement_range_m[1]:
            raise ValueError('Arc displacement is outside its configured range')
        minimum, maximum = self._initial_joint_state_range(target_m)
        if not minimum <= initial_joint_state <= maximum:
            raise ValueError('Arc motion must stay between both end-stop clearances')

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        placement = layout.assets[self.goal.asset_name]
        if abs(placement.orientation_xyzw[0]) > 1e-9 or abs(placement.orientation_xyzw[1]) > 1e-9:
            raise ValueError('Arc rail placement must have a yaw-only orientation')
        yaw_rad = 2 * math.atan2(placement.orientation_xyzw[2], placement.orientation_xyzw[3])
        minimum, maximum = self._rotated_bounds_env_m(yaw_rad)
        for axis, (lower, upper) in enumerate(self._origin_ranges_env_m(context, minimum, maximum)):
            if not lower - 1e-9 <= placement.position_m[axis] <= upper + 1e-9:
                raise ValueError('The rail origin must stay in the central region with its full sweep inside the placement area')
        if not math.isclose(placement.position_m[2] + minimum[2],
                            context.table_top_z_m + self.config.layout.spawn_clearance_m, abs_tol=1e-9):
            raise ValueError('The arc rail bottom must lie at its tabletop spawn height')

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            target_displacement_cm=AnswerUnit.LENGTH.format(layout.parameters["target_displacement_m"]),
            tolerance_cm=AnswerUnit.LENGTH.format(self.config.position_tolerance_m),
            center_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa.center_tolerance_m),
            radius_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa.radius_tolerance_m),
        )

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        if self.config.evaluation.mode != EvaluationMode.VISUAL_ASSISTED:
            return TaskVisuals()
        placement = layout.assets[self.goal.asset_name]
        joint_pose_env = compose_pose(Pose(placement.position_m, placement.orientation_xyzw), self._joint.joint_pose_base)
        return TaskVisuals(assistance_cuboids=arc_ruler(
            joint_pose_env, self._joint.body_pose_joint, self._joint.joint_limits, self.goal.radius_m,
            self.config.measurement_radial_offset_m, self.config.measurement_tick_spacing_m,
            self.config.measurement_label_every, context.table_top_z_m,
        ))
