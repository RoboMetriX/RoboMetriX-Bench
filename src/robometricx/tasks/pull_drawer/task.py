import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

import torch
from pydantic import model_validator

from robometricx.config.base import FiniteFloat, Name, Position2, Position3, PositiveFloat
from robometricx.config.models.scene import SceneConfig
from robometricx.skills.geometry import compose_pose, quaternion_xyzw_from_rpy, rotate_vector_xyzw
from robometricx.skills.models import Pose, Slide, SkillRequest, Zero
from robometricx.tasks.common.articulated_object import ArticulatedObjects
from robometricx.tasks.common.answers import AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    JointPositions, LayoutParameters, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from .ruler import LinearRulerConfig, linear_ruler
from .scoring import linear_score
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid
from .qa import DrawerInitialStateGoal, DrawerQaConfig


class PullDrawerTaskConfig(TaskConfig):
    qa: DrawerQaConfig
    ruler: LinearRulerConfig
    handle_prim_path: Name
    cabinet_center_x_range_env_m: Position2
    cabinet_center_y_range_env_m: Position2
    cabinet_yaw_range_env_deg: tuple[FiniteFloat, FiniteFloat]
    target_displacement_range_m: tuple[PositiveFloat, PositiveFloat]
    position_tolerance_m: PositiveFloat
    position_upper_m: PositiveFloat

    @model_validator(mode='after')
    def _validate_ranges(self) -> Self:
        if self.position_upper_m <= self.position_tolerance_m:
            raise ValueError('Execution score upper limit must exceed the success tolerance')
        if any(lower > upper for lower, upper in (
            self.cabinet_center_x_range_env_m, self.cabinet_center_y_range_env_m,
            self.cabinet_yaw_range_env_deg, self.target_displacement_range_m,
        )):
            raise ValueError('Cabinet placement and displacement ranges must be ordered lower to upper')
        if not -90 < self.cabinet_yaw_range_env_deg[0] <= self.cabinet_yaw_range_env_deg[1] < 90:
            raise ValueError('Cabinet yaw must keep the drawer facing toward negative environment Y')
        if self.target_displacement_range_m[0] <= self.position_tolerance_m:
            raise ValueError('Target displacement must exceed the success tolerance')
        return self


@dataclass(frozen=True, slots=True)
class PullDrawerGoal:
    asset_name: str
    joint_name: str
    position_tolerance_m: float
    position_upper_m: float
    handle_position_base_m: Position3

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
            raise ValueError('Drawer observations must have shape (num_envs, 1)')
        tolerance_m = self.position_tolerance_m + torch.finfo(distance_m.dtype).eps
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
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason='Non-finite drawer joint state')
        displacement_m = initial_distance_m - distance_m
        error_m = abs(displacement_m - target_displacement_m)
        success = bool(self.check_success({
            name: value.unsqueeze(0) for name, value in observation.items()
        })[0])
        score = linear_score(error_m, self.position_tolerance_m, self.position_upper_m)
        return EvaluationResult(
            success=success, progress=score / 100,
            metrics={
                'distance_m': distance_m, 'initial_distance_m': initial_distance_m,
                'displacement_m': displacement_m, 'target_displacement_m': target_displacement_m,
                'position_error_m': error_m,
            },
            failure_reason=None if success else 'Travel is outside the target displacement tolerance',
        )


class PullDrawerTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        return {}

    config: PullDrawerTaskConfig
    objects: ArticulatedObjects
    goal: PullDrawerGoal | DrawerInitialStateGoal

    def __init__(self, config: PullDrawerTaskConfig, objects: ArticulatedObjects) -> None:
        if len(objects.assets) != 1:
            raise ValueError('Pull drawer requires one cabinet articulation')
        asset_name, = objects.assets
        metadata = objects.metadata[asset_name]
        if len(metadata.joints) != 1:
            raise ValueError('Pull drawer requires one movable drawer joint')
        (joint_name, joint), = metadata.joints.items()
        if (
            joint.joint_type != 'prismatic' or joint.driven
            or joint.body_name != metadata.moving_body_name
            or rotate_vector_xyzw(joint.joint_pose_base.orientation_xyzw, joint.axis_joint) != (0.0, 1.0, 0.0)
        ):
            raise ValueError('The drawer must open along negative local Y on a passive prismatic joint')
        lower_m, upper_m = joint.joint_limits
        if (
            upper_m != 0.0 or not math.isfinite(lower_m)
            or config.target_displacement_range_m[1] + config.position_tolerance_m > -lower_m
        ):
            raise ValueError('The drawer must close at zero and fit the requested travel within its limits')
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(objects.assets[asset_name].usd_path))
        handle = stage.GetPrimAtPath(config.handle_prim_path)
        if not handle or not handle.IsA(UsdGeom.Mesh):
            raise ValueError('handle_prim_path must identify the horizontal handle bar mesh')
        bounds = UsdGeom.BBoxCache(0.0, [UsdGeom.Tokens.default_], useExtentsHint=False, ignoreVisibility=True)
        handle_position_base_m = tuple(bounds.ComputeRelativeBound(handle, stage.GetDefaultPrim()).ComputeAlignedRange().GetMidpoint())
        outward_direction_base = rotate_vector_xyzw(
            joint.joint_pose_base.orientation_xyzw, tuple(-value for value in joint.axis_joint))
        super().__init__(
            task_id=config.task, config=config,
            objects=objects,
            goal=(DrawerInitialStateGoal(asset_name, joint_name,
                                         outward_direction_base, config.qa)
                  if config.evaluation.mode == EvaluationMode.QA
                  else PullDrawerGoal(asset_name, joint_name, config.position_tolerance_m,
                                      config.position_upper_m, handle_position_base_m)),
        )

    def _cabinet_center_ranges(
        self, context: PlacementContext, cabinet_yaw_env_rad: float,
    ) -> tuple[Position2, Position2]:
        width_m, depth_m, _ = self.metadata[self.goal.asset_name].size
        travel_m = -self.metadata[self.goal.asset_name].joints[self.goal.joint_name].joint_limits[0]
        cabinet_orientation_env_xyzw = quaternion_xyzw_from_rpy(0.0, 0.0, cabinet_yaw_env_rad)
        sweep_corners_env_m = [
            rotate_vector_xyzw(cabinet_orientation_env_xyzw, (x, y, 0.0))
            for x in (-width_m / 2, width_m / 2)
            for y in (-depth_m / 2 - travel_m, depth_m / 2)
        ]
        center_ranges_env_m: list[Position2] = []
        for axis, (configured_range_env_m, placement_range_env_m) in enumerate(zip(
            (self.config.cabinet_center_x_range_env_m, self.config.cabinet_center_y_range_env_m),
            (context.x_range_m, context.y_range_m), strict=True,
        )):
            table_center_env_m = context.table.position_m[axis]
            table_half_size_m = context.table.size_m[axis] / 2
            lower_env_m = max(
                configured_range_env_m[0], placement_range_env_m[0],
                table_center_env_m - table_half_size_m - min(point[axis] for point in sweep_corners_env_m),
            )
            upper_env_m = min(
                configured_range_env_m[1], placement_range_env_m[1],
                table_center_env_m + table_half_size_m - max(point[axis] for point in sweep_corners_env_m),
            )
            if lower_env_m > upper_env_m:
                raise ValueError('Cabinet center ranges must leave room for the full drawer sweep on the tabletop')
            center_ranges_env_m.append((lower_env_m, upper_env_m))
        return center_ranges_env_m[0], center_ranges_env_m[1]

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a non-negative integer')
        rng = random.Random(seed)
        target_displacement_m = AnswerUnit.LENGTH.quantize(rng.uniform(*self.config.target_displacement_range_m))
        cabinet_yaw_env_rad = math.radians(rng.uniform(*self.config.cabinet_yaw_range_env_deg))
        x_range_env_m, y_range_env_m = self._cabinet_center_ranges(context, cabinet_yaw_env_rad)
        return TaskLayout(
            task_id=self.task_id, seed=seed,
            assets={self.goal.asset_name: AssetPlacement(
                position_m=(
                    rng.uniform(*x_range_env_m), rng.uniform(*y_range_env_m),
                    context.table_top_z_m + self.config.layout.spawn_clearance_m,
                ),
                orientation_xyzw=quaternion_xyzw_from_rpy(0.0, 0.0, cabinet_yaw_env_rad),
            )},
            joint_state={self.goal.asset_name: {self.goal.joint_name: 0.0}},
            parameters={
                'initial_distance_m': 0.0,
                'target_displacement_m': target_displacement_m,
            },
        )

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state != {self.goal.asset_name: {self.goal.joint_name: 0.0}}:
            raise ValueError('The drawer must start closed')
        if (
            set(layout.parameters) != {'initial_distance_m', 'target_displacement_m'}
            or layout.parameters['initial_distance_m'] != 0.0
        ):
            raise ValueError('The layout must specify the closed start and target displacement')
        minimum_m, maximum_m = self.config.target_displacement_range_m
        if not minimum_m <= layout.parameters['target_displacement_m'] <= maximum_m:
            raise ValueError('Target displacement is outside its configured range')

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        cabinet_placement_env = layout.assets[self.goal.asset_name]
        x, y, z, w = cabinet_placement_env.orientation_xyzw
        if abs(x) > 1e-9 or abs(y) > 1e-9:
            raise ValueError('Cabinet placement must have a yaw-only orientation')
        cabinet_yaw_env_rad = math.atan2(2 * w * z, 1 - 2 * z * z)
        lower_yaw_rad, upper_yaw_rad = map(math.radians, self.config.cabinet_yaw_range_env_deg)
        if not lower_yaw_rad - 1e-9 <= cabinet_yaw_env_rad <= upper_yaw_rad + 1e-9:
            raise ValueError('Cabinet yaw is outside its configured range')
        for position_env_m, bounds_env_m in zip(
            cabinet_placement_env.position_m[:2],
            self._cabinet_center_ranges(context, cabinet_yaw_env_rad), strict=True,
        ):
            if not bounds_env_m[0] <= position_env_m <= bounds_env_m[1]:
                raise ValueError('Cabinet placement exceeds its center ranges or the tabletop sweep bounds')
        if not math.isclose(
            cabinet_placement_env.position_m[2],
            context.table_top_z_m + self.config.layout.spawn_clearance_m, abs_tol=1e-9,
        ):
            raise ValueError('The cabinet bottom must lie at its tabletop spawn height')

    def expert(self, scene: SceneConfig, layout: TaskLayout) -> Iterator[SkillRequest]:
        asset_name = self.goal.asset_name
        joint = self.objects.metadata[asset_name].joints[self.goal.joint_name]
        placement = layout.assets[asset_name]
        asset_pose_env = Pose(placement.position_m, placement.orientation_xyzw)
        joint_pose_env = compose_pose(asset_pose_env, joint.joint_pose_base)
        target_joint_position_m = -layout.parameters['target_displacement_m']
        offset_pose_joint = Pose(
            tuple(component * target_joint_position_m for component in joint.axis_joint),
            (0.0, 0.0, 0.0, 1.0),
        )
        yield Slide(
            object_name=asset_name, arm='auto',
            target_object_pose_env=compose_pose(joint_pose_env, compose_pose(offset_pose_joint, joint.body_pose_joint)),
            axis_env=rotate_vector_xyzw(joint_pose_env.orientation_xyzw, joint.axis_joint),
            position_tolerance_m=self.config.position_tolerance_m,
        )
        yield Zero('auto')

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            target_displacement_cm=AnswerUnit.LENGTH.format(layout.parameters["target_displacement_m"]),
            tolerance_cm=AnswerUnit.LENGTH.format(self.config.position_tolerance_m),
            qa_direction_tolerance_deg=AnswerUnit.ANGLE.format(self.config.qa.direction_tolerance_deg),
        )

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        if self.config.evaluation.mode != EvaluationMode.VISUAL_ASSISTED:
            return TaskVisuals()
        placement = layout.assets[self.goal.asset_name]
        cabinet_pose_env = Pose(placement.position_m, placement.orientation_xyzw)
        width_m = self.metadata[self.goal.asset_name].size[0]
        ruler_pose_base = Pose(
            (width_m / 2, self.goal.handle_position_base_m[1], self.goal.handle_position_base_m[2]),
            quaternion_xyzw_from_rpy(0.0, 0.0, -math.pi / 2),
        )
        ruler_pose_env = compose_pose(cabinet_pose_env, ruler_pose_base)
        travel_m = -self.metadata[self.goal.asset_name].joints[self.goal.joint_name].joint_limits[0]
        cuboids = []
        for cuboid in linear_ruler((0.0, 0.0, 0.0), travel_m, self.config.ruler):
            pose_env = compose_pose(ruler_pose_env, Pose(cuboid.position_env_m, cuboid.orientation_env_xyzw))
            cuboids.append(VisualCuboid(pose_env.position_m, cuboid.size_m,
                                       pose_env.orientation_xyzw, cuboid.color_rgb))
        return TaskVisuals(assistance_cuboids=tuple(cuboids))
