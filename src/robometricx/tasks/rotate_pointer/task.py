import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import Literal, Self

import torch
from pydantic import model_validator

from robometricx.config.base import FiniteFloat, FrozenModel, Name, PositiveFloat, PositiveInt, UnitIntervalFloat
from robometricx.skills.geometry import compose_pose, rotate_vector_xyzw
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
from .visuals import dial_scale


class PointerMarkersConfig(FrozenModel):
    zero_mark_prim_path: Name
    surface_clearance_m: PositiveFloat
    zero_color_rgb: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    tick_color_rgb: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]


class RotatePointerTaskConfig(TaskConfig):
    task: Literal["rotate_pointer"] = "rotate_pointer"
    target_angle_range_deg: tuple[PositiveInt, PositiveInt]
    dial_center_x_range_env_m: tuple[FiniteFloat, FiniteFloat]
    dial_center_y_range_env_m: tuple[FiniteFloat, FiniteFloat]
    angle_tolerance_deg: PositiveFloat = 0.5
    qa_position_tolerance_m: PositiveFloat = 0.001
    markers: PointerMarkersConfig

    @model_validator(mode='after')
    def _validate_ranges(self) -> Self:
        lower_deg, upper_deg = self.target_angle_range_deg
        if not self.angle_tolerance_deg < lower_deg <= upper_deg <= 360:
            raise ValueError('Target angles must be ordered, exceed the tolerance, and lie within one revolution')
        if any(lower_m > upper_m for lower_m, upper_m in (
            self.dial_center_x_range_env_m, self.dial_center_y_range_env_m,
        )):
            raise ValueError('Dial center ranges must be ordered lower to upper')
        return self


@dataclass(frozen=True, slots=True)
class RotatePointerGoal:
    asset_name: str
    joint_name: str
    config: RotatePointerTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            'joint_state': JointPositions(self.asset_name, (self.joint_name,)),
            'target_angle_deg': LayoutParameters(('target_angle_deg',)),
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        joint_state = observation['joint_state']
        target_angle_deg = observation['target_angle_deg']
        if joint_state.ndim != 2 or joint_state.shape[1] != 1 or target_angle_deg.shape != joint_state.shape:
            raise ValueError('Pointer evaluator observations must have shape (num_envs, 1)')
        error_rad = (joint_state + torch.deg2rad(target_angle_deg)).abs()
        tolerance_rad = math.radians(self.config.angle_tolerance_deg) + torch.finfo(joint_state.dtype).eps
        return (torch.isfinite(joint_state) & torch.isfinite(target_angle_deg) & (error_rad <= tolerance_rad)).all(dim=1)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        joint_state = float(observation['joint_state'].item())
        target_angle_deg = float(observation['target_angle_deg'].item())
        if not math.isfinite(joint_state) or not math.isfinite(target_angle_deg):
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason='Non-finite pointer joint state or target')
        clockwise_angle_deg = -math.degrees(joint_state)
        error_deg = abs(clockwise_angle_deg - target_angle_deg)
        success = bool(self.check_success({name: value.unsqueeze(0) for name, value in observation.items()})[0])
        return EvaluationResult(
            success=success,
            progress=1.0 if success else max(0.0, 1.0 - error_deg / target_angle_deg),
            metrics={'clockwise_angle_deg': clockwise_angle_deg, 'target_angle_deg': target_angle_deg,
                     'angle_error_deg': error_deg},
            failure_reason=None if success else 'Pointer rotation is outside the target angle tolerance',
        )


@dataclass(frozen=True, slots=True)
class PointerPivotGoal:
    asset_name: str
    joint_name: str
    pivot_pose_base: Pose
    position_tolerance_m: float

    def answer_fields(self) -> tuple[str, ...]:
        return ('pivot_x_env_m', 'pivot_y_env_m')

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            field: AnswerField(
                f'Initial rotation pivot center projected onto the tabletop: environment-frame {axis} coordinate.',
                AnswerUnit.LENGTH,
            ) for field, axis in zip(self.answer_fields(), ('X', 'Y'), strict=True)
        }

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {'joint_state': JointPositions(self.asset_name, (self.joint_name,))}

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        joint_state = observation['joint_state']
        return torch.zeros(joint_state.shape[0], dtype=torch.bool, device=joint_state.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(
            success=False, progress=0.0, metrics={'report_coverage': 0.0},
            failure_reason='No pivot coordinates submitted',
        )

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()):
            raise ValueError('Submit exactly pivot_x_env_m and pivot_y_env_m')
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in answers.values()):
            raise ValueError('Pivot coordinates must be finite numbers in meters')
        dial_pose_env = layout.assets[self.asset_name]
        pivot_position_env_m = compose_pose(
            Pose(dial_pose_env.position_m, dial_pose_env.orientation_xyzw), self.pivot_pose_base,
        ).position_m
        position_error_m = math.hypot(answers['pivot_x_env_m'] - pivot_position_env_m[0],
                                     answers['pivot_y_env_m'] - pivot_position_env_m[1])
        success = position_error_m <= self.position_tolerance_m + 1e-12
        return EvaluationResult(
            success=success, progress=float(success),
            metrics={
                'report_coverage': 1.0,
                'estimated_pivot_x_env_m': answers['pivot_x_env_m'],
                'estimated_pivot_y_env_m': answers['pivot_y_env_m'],
                'true_pivot_x_env_m': pivot_position_env_m[0],
                'true_pivot_y_env_m': pivot_position_env_m[1],
                'position_error_m': position_error_m,
                'position_tolerance_m': self.position_tolerance_m,
            },
            failure_reason=None if success else 'Pivot position error exceeds the configured tolerance',
        )


class RotatePointerTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        return {}

    config: RotatePointerTaskConfig
    objects: ArticulatedObjects
    goal: RotatePointerGoal | PointerPivotGoal

    def __init__(self, config: RotatePointerTaskConfig, objects: ArticulatedObjects) -> None:
        if len(objects.assets) != 1:
            raise ValueError('Pointer rotation requires exactly one dial articulation')
        asset_name = next(iter(objects.assets))
        metadata = objects.metadata[asset_name]
        if len(metadata.joints) != 1:
            raise ValueError('Pointer rotation requires exactly one movable joint')
        joint_name, joint = next(iter(metadata.joints.items()))
        if (joint.joint_type != 'revolute' or joint.driven or joint.body_name != metadata.moving_body_name
                or rotate_vector_xyzw(joint.joint_pose_base.orientation_xyzw, joint.axis_joint) != (0.0, 0.0, 1.0)):
            raise ValueError('Pointer rotation requires a passive +Z revolute joint on the pointer')
        if not joint.joint_limits[0] <= -math.radians(config.target_angle_range_deg[1]) < 0 <= joint.joint_limits[1]:
            raise ValueError('The joint limits must support the configured clockwise rotation from zero')
        if config.evaluation.mode == EvaluationMode.QA:
            goal = PointerPivotGoal(asset_name, joint_name, joint.joint_pose_base, config.qa_position_tolerance_m)
        else:
            goal = RotatePointerGoal(asset_name, joint_name, config)
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a non-negative integer')
        rng = random.Random(seed)
        target_angle_deg = rng.randint(*self.config.target_angle_range_deg)
        layout = TaskLayout(
            task_id=self.task_id, seed=seed,
            assets={self.goal.asset_name: AssetPlacement(
                position_m=(
                    rng.uniform(*self.config.dial_center_x_range_env_m),
                    rng.uniform(*self.config.dial_center_y_range_env_m),
                    context.table_top_z_m + self.config.layout.spawn_clearance_m,
                ),
                orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )},
            joint_state={self.goal.asset_name: {self.goal.joint_name: 0.0}},
            parameters={'target_angle_deg': target_angle_deg},
        )
        self.validate_layout(context, layout)
        return layout

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        for center_env_m, bounds_env_m in zip(
            layout.assets[self.goal.asset_name].position_m[:2],
            (self.config.dial_center_x_range_env_m, self.config.dial_center_y_range_env_m),
        ):
            if not bounds_env_m[0] <= center_env_m <= bounds_env_m[1]:
                raise ValueError('The dial center must lie within its configured ranges')
        if layout.joint_state != {self.goal.asset_name: {self.goal.joint_name: 0.0}}:
            raise ValueError('The pointer must start at the red zero mark')
        if set(layout.parameters) != {'target_angle_deg'}:
            raise ValueError('Layout must specify target_angle_deg')
        target_angle_deg = layout.parameters['target_angle_deg']
        if (not target_angle_deg.is_integer()
                or not self.config.target_angle_range_deg[0] <= target_angle_deg <= self.config.target_angle_range_deg[1]):
            raise ValueError('Target angle must be an integer within its configured range')

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        dial_pose_env = layout.assets[self.goal.asset_name]
        if not math.isclose(
            dial_pose_env.position_m[2],
            context.table_top_z_m + self.config.layout.spawn_clearance_m, abs_tol=1e-9,
        ):
            raise ValueError('The dial bottom must lie at its tabletop spawn height')
        if any(abs(value) > 1e-9 for value in dial_pose_env.orientation_xyzw[:3]):
            raise ValueError('The dial must be horizontal with the red mark along +Y')
        for axis, bounds_env_m in enumerate((context.x_range_m, context.y_range_m)):
            center_env_m = dial_pose_env.position_m[axis]
            if not bounds_env_m[0] <= center_env_m <= bounds_env_m[1]:
                raise ValueError('The dial center must lie in the robot placement area')
            half_extent_m = self.metadata[self.goal.asset_name].size[axis] / 2
            table_lower_env_m = context.table.position_m[axis] - context.table.size_m[axis] / 2
            table_upper_env_m = context.table.position_m[axis] + context.table.size_m[axis] / 2
            if not table_lower_env_m <= center_env_m - half_extent_m < center_env_m + half_extent_m <= table_upper_env_m:
                raise ValueError('The fixed dial footprint must fit on the tabletop')

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            target_angle_deg=AnswerUnit.ANGLE.format(layout.parameters["target_angle_deg"]),
            angle_tolerance_deg=AnswerUnit.ANGLE.format(self.config.angle_tolerance_deg),
            qa_position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa_position_tolerance_m),
        )

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        marker = self.config.markers
        zero_mark_position_base_m, zero_mark_size_m = _zero_mark_geometry(
            self.assets[self.goal.asset_name].usd_path, marker.zero_mark_prim_path,
        )
        pivot_position_base_m = self.metadata[self.goal.asset_name].joints[self.goal.joint_name].joint_pose_base.position_m
        zero_offset_base_m = tuple(
            position - pivot
            for position, pivot in zip(zero_mark_position_base_m, pivot_position_base_m, strict=True)
        )
        zero_radius_m = math.hypot(*zero_offset_base_m[:2])
        radius_m = zero_radius_m + zero_mark_size_m[1] / 2.0
        dial_pose_env = layout.assets[self.goal.asset_name]
        midpoint_radius_m = radius_m/2
        midpoint_offset_base_m = (
            zero_offset_base_m[0]*midpoint_radius_m/zero_radius_m,
            zero_offset_base_m[1]*midpoint_radius_m/zero_radius_m,
            zero_offset_base_m[2]+marker.surface_clearance_m,
        )
        marker_pose_env = compose_pose(
            Pose(dial_pose_env.position_m, dial_pose_env.orientation_xyzw),
            Pose(tuple(pivot+offset for pivot, offset in zip(pivot_position_base_m, midpoint_offset_base_m, strict=True)),
                 (0.0, 0.0, 0.0, 1.0)),
        )
        zero_mark = VisualCuboid(
            marker_pose_env.position_m, (zero_mark_size_m[0], radius_m, zero_mark_size_m[2]),
            marker_pose_env.orientation_xyzw, marker.zero_color_rgb,
        )
        if self.config.evaluation.mode != EvaluationMode.VISUAL_ASSISTED:
            return TaskVisuals(cuboids=(zero_mark,))
        center_pose_env = compose_pose(
            Pose(dial_pose_env.position_m, dial_pose_env.orientation_xyzw),
            Pose((pivot_position_base_m[0], pivot_position_base_m[1],
                  pivot_position_base_m[2]+zero_offset_base_m[2]+marker.surface_clearance_m+0.002),
                 (0.0, 0.0, 0.0, 1.0)),
        )
        zero_direction_env = rotate_vector_xyzw(dial_pose_env.orientation_xyzw, zero_offset_base_m)
        dial_radius_m = max(self.metadata[self.goal.asset_name].size[:2])/2
        scale = dial_scale(center_pose_env.position_m, math.atan2(zero_direction_env[1], zero_direction_env[0]), dial_radius_m)
        return TaskVisuals(cuboids=(zero_mark, *scale.cuboids), meshes=scale.meshes)


@cache
def _zero_mark_geometry(
    usd_path: str, prim_path: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsA(UsdGeom.Mesh):
        raise ValueError(f'Zero mark must identify a mesh in {usd_path}: {prim_path}')
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeRelativeBound(
        prim, stage.GetDefaultPrim(),
    ).ComputeAlignedRange()
    return tuple(bounds.GetMidpoint()), tuple(bounds.GetSize())
