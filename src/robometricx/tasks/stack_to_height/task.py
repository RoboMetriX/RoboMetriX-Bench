"""Tower construction to a target height within a marked region."""

import itertools
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

import torch
from pydantic import model_validator
from torch import Tensor

from robometricx.config.base import Position2, PositiveFloat
from robometricx.config.models.scene import SceneConfig
from robometricx.skills.geometry import offset_z_env
from robometricx.tasks.common.answers import AnswerUnit
from robometricx.skills.models import Pick, Place, Pose, SkillRequest, Transport, Zero
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation,
    EvaluationResult,
    EvaluatorObservation,
    FixedPositions,
    LayoutParameters,
    ObjectContactForces,
    ObjectOrientations,
    ObjectPositions,
    ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import (
    PlacementContext,
    generate_tabletop_layout,
    validate_tabletop_layout,
)
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid

from .qa_scoring import StackHeightQAConfig
from .rulers import HeightRulerConfig, height_rulers

PARAMETERS = ("target_height_m", "tower_x_env_m", "tower_y_env_m")


class StackToHeightTaskConfig(TaskConfig):
    target_height_range_m: tuple[PositiveFloat, PositiveFloat]
    tower_x_range_env_m: Position2
    tower_y_range_env_m: Position2
    source_x_range_env_m: Position2
    source_y_range_env_m: Position2
    region_width_m: PositiveFloat
    block_colors_rgb: tuple[tuple[float, float, float], ...]
    region_color_rgb: tuple[float, float, float]
    height_tolerance_m: PositiveFloat
    support_force_threshold_n: PositiveFloat
    ruler: HeightRulerConfig
    qa: StackHeightQAConfig

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        for name in ("target_height_range_m", "tower_x_range_env_m", "tower_y_range_env_m", "source_x_range_env_m", "source_y_range_env_m"):
            if getattr(self, name)[0] > getattr(self, name)[1]:
                raise ValueError(f"{name} must be ordered")
        return self


@dataclass(frozen=True, slots=True)
class StackToHeightGoal:
    object_names: tuple[str, ...]
    object_sizes_m: tuple[tuple[float, float, float], ...]
    config: StackToHeightTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions": ObjectPositions(self.object_names),
            "orientations": ObjectOrientations(self.object_names),
            "table": FixedPositions(((0.0, 0.0, context.table_top_z_m),)),
            "parameters": LayoutParameters(PARAMETERS),
            "contact_forces_env_n": ObjectContactForces(self.object_names, (*self.object_names, "table")),
        }

    def _geometry(self, observation: BatchedEvaluatorObservation) -> tuple[Tensor, Tensor, Tensor]:
        object_positions_env_m = observation["positions"]
        batch, count = object_positions_env_m.shape[:2]
        expected_shapes = {
            "positions": (batch, len(self.object_names), 3),
            "orientations": (batch, count, 4),
            "table": (batch, 1, 3), "parameters": (batch, 3),
        }
        if any(observation[name].shape != shape for name, shape in expected_shapes.items()):
            raise ValueError("invalid stack-to-height evaluator observation shapes")
        orientation_norms = observation["orientations"].norm(dim=-1, keepdim=True)
        x, y, z, w = (observation["orientations"] / orientation_norms.clamp_min(1e-8)).unbind(-1)
        object_rotations_env = torch.stack((
            1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
            2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
            2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
        ), dim=-1).reshape(batch, count, 3, 3)
        object_sizes_object_m = object_positions_env_m.new_tensor(self.object_sizes_m)
        object_extents_env_m = (object_rotations_env.abs() * (object_sizes_object_m / 2)[None, :, None, :]).sum(dim=-1)
        parameters = observation["parameters"]
        object_offset_env_xy_m = object_positions_env_m[..., :2] - parameters[:, None, 1:3]
        inside = (object_offset_env_xy_m.abs() + object_extents_env_m[..., :2] <= self.config.region_width_m / 2).all(dim=-1)
        overlaps = (object_offset_env_xy_m.abs() - object_extents_env_m[..., :2] < self.config.region_width_m / 2).all(dim=-1)
        object_top_z_env_m = object_positions_env_m[..., 2] + object_extents_env_m[..., 2]
        return inside, overlaps, object_top_z_env_m

    def _measure(self, observation: BatchedEvaluatorObservation) -> tuple[Tensor, Tensor]:
        tower, _, object_top_z_env_m = self._geometry(observation)
        finite = torch.stack(tuple(observation[name].flatten(1).isfinite().all(dim=1)
                                   for name in ("positions", "orientations", "table", "parameters"))).all(dim=0)
        height_m = (
            torch.where(tower, object_top_z_env_m, observation["table"][:, :, 2]).amax(dim=1)
            - observation["table"][:, 0, 2]
        ).clamp_min(0)
        height_error_m = (height_m - observation["parameters"][:, 0]).abs()
        success = finite & tower.any(dim=1) & (height_error_m <= self.config.height_tolerance_m)
        return success, height_error_m

    def tower_constraints(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        inside, members, _ = self._geometry(observation)
        forces_env_n = observation["contact_forces_env_n"]
        object_z_env_m = observation["positions"][..., 2]
        supported_by = ((forces_env_n[..., :-1, 2] > self.config.support_force_threshold_n)
                        & (object_z_env_m[:, :, None] > object_z_env_m[:, None, :]))
        connected = supported_by | supported_by.transpose(1, 2)
        for _ in self.object_names:
            members = members | (connected & members[:, None, :]).any(dim=-1)
        grounded = (forces_env_n[..., -1, 2] > self.config.support_force_threshold_n) & members
        supported = grounded
        for _ in self.object_names:
            supported = supported | (supported_by & supported[:, None, :]).any(dim=-1)
        valid = torch.stack(tuple(value.flatten(1).isfinite().all(dim=1)
                                  for value in observation.values())).all(dim=0)
        valid &= (observation["orientations"].norm(dim=-1) > 1e-8).all(dim=1)
        present = members.any(dim=1)
        return {
            "single_tower": valid & present & (grounded.sum(dim=1) == 1) & (supported | ~members).all(dim=1),
            "inside_region": valid & present & (inside | ~members).all(dim=1),
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        success, _ = self._measure(observation)
        return success

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not torch.isfinite(observation[name]).all()
               for name in ("positions", "orientations", "table", "parameters")):
            return EvaluationResult(success=False, progress=0.0, failure_reason="Non-finite tower observation")
        passed, height_error_m = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        success = bool(passed.item())
        return EvaluationResult(
            success=success,
            progress=float(success),
            metrics={"height_error_m": height_error_m.item()},
            failure_reason=None if success else "No block is fully inside the build region or tower height is outside tolerance",
        )


class StackToHeightTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        values = self.goal.tower_constraints({name: value.unsqueeze(0) for name, value in observation.items()})
        return {"tower": {name: bool(passed[0]) for name, passed in values.items()}}

    config: StackToHeightTaskConfig
    objects: RigidObjects
    goal: StackToHeightGoal

    def __init__(self, config: StackToHeightTaskConfig, objects: RigidObjects) -> None:
        sizes_m = tuple(metadata.size for metadata in objects.metadata.values())
        heights_cm = tuple(round(size[2] * 100) for size in sizes_m)
        if any(not math.isclose(size[2] * 100, height, abs_tol=1e-6) for size, height in zip(sizes_m, heights_cm, strict=True)):
            raise ValueError("block heights must be integer centimetres")
        if any(asset.kinematic for asset in objects.assets.values()) or any(size[:2] != sizes_m[0][:2] for size in sizes_m):
            raise ValueError("stacking requires dynamic blocks with matching footprints")
        if math.hypot(*sizes_m[0][:2]) >= config.region_width_m:
            raise ValueError("the build region must contain a rotated block")
        if config.ruler.height_m < max(size[2] for size in sizes_m):
            raise ValueError("height rulers must cover every block")
        goal_type = StackToHeightGoal
        if config.evaluation.mode == EvaluationMode.QA:
            from .qa import StackToHeightQAGoal
            goal_type = StackToHeightQAGoal
        super().__init__(config.task, config, objects, goal_type(tuple(objects.assets), sizes_m, config))

    def combinations(self, names: tuple[str, ...]) -> dict[int, list[tuple[str, ...]]]:
        heights: dict[int, list[tuple[str, ...]]] = {}
        lower_m, upper_m = self.config.target_height_range_m
        for block_count in range(1, len(names) + 1):
            for combination in itertools.combinations(names, block_count):
                height_cm = sum(round(self.metadata[name].size[2] * 100) for name in combination)
                if lower_m - 1e-9 <= height_cm / 100 <= upper_m + 1e-9:
                    heights.setdefault(height_cm, []).append(combination)
        return heights

    def _source_context(self, context: PlacementContext) -> PlacementContext:
        return context.model_copy(update={
            "x_range_m": (max(context.x_range_m[0], self.config.source_x_range_env_m[0]), min(context.x_range_m[1], self.config.source_x_range_env_m[1])),
            "y_range_m": (max(context.y_range_m[0], self.config.source_y_range_env_m[0]), min(context.y_range_m[1], self.config.source_y_range_env_m[1])),
        })

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        combinations = self.combinations(tuple(self.assets))
        if not combinations:
            raise ValueError("no feasible target heights for the block library")
        height_cm = rng.choice(sorted(combinations))
        tower_x_env_m = rng.uniform(*self.config.tower_x_range_env_m)
        tower_y_env_m = rng.uniform(*self.config.tower_y_range_env_m)
        region_size_m = (self.config.region_width_m, self.config.region_width_m, 0.0002)
        source_layout = generate_tabletop_layout(
            task_id=self.task_id, context=self._source_context(context),
            asset_sizes_m={**{name: self.metadata[name].size for name in self.assets}, "build_region": region_size_m},
            fixed_asset_placements={"build_region": AssetPlacement(
                position_m=(tower_x_env_m, tower_y_env_m, context.table_top_z_m),
                orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )}, seed=seed, **self.config.layout.model_dump(),
        )
        layout = TaskLayout(
            task_id=self.task_id, seed=seed,
            assets={name: source_layout.assets[name] for name in self.assets},
            parameters={
                "target_height_m": height_cm / 100,
                "tower_x_env_m": tower_x_env_m,
                "tower_y_env_m": tower_y_env_m,
            },
        )
        self.validate_layout(context, layout)
        return layout

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if set(layout.parameters) != set(PARAMETERS) or layout.joint_state:
            raise ValueError("stacking layout must contain the target height and build position")
        height_cm = round(layout.parameters["target_height_m"] * 100)
        if not math.isclose(height_cm / 100, layout.parameters["target_height_m"], abs_tol=1e-9) or height_cm not in self.combinations(tuple(self.assets)):
            raise ValueError("target height must have a feasible block combination")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        validate_tabletop_layout(
            task_id=self.task_id, context=self._source_context(context),
            layout=layout,
            asset_sizes_m={name: self.metadata[name].size for name in self.assets},
            spawn_clearance_m=self.config.layout.spawn_clearance_m,
            minimum_object_gap_m=self.config.layout.minimum_object_gap_m,
        )
        for coordinate, configured, workspace in (
            (layout.parameters["tower_x_env_m"], self.config.tower_x_range_env_m, context.x_range_m),
            (layout.parameters["tower_y_env_m"], self.config.tower_y_range_env_m, context.y_range_m),
        ):
            half_width_m = self.config.region_width_m / 2
            if not configured[0] <= coordinate <= configured[1] or not workspace[0] <= coordinate - half_width_m < coordinate + half_width_m <= workspace[1]:
                raise ValueError("the build region must fit in the robot workspace")
        for name in self.assets:
            x_m, y_m, _ = layout.assets[name].position_m
            radius_m = math.hypot(*self.metadata[name].size[:2]) / 2
            if abs(x_m - layout.parameters["tower_x_env_m"]) < self.config.region_width_m / 2 + radius_m and abs(y_m - layout.parameters["tower_y_env_m"]) < self.config.region_width_m / 2 + radius_m:
                raise ValueError("source blocks must start outside the build region")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            target_height_cm=AnswerUnit.LENGTH.format(layout.parameters['target_height_m']), block_count=len(self.assets),
            tolerance_cm=AnswerUnit.LENGTH.format(self.config.height_tolerance_m),
            qa_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa.height_tolerance_m),
        )

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        palette = list(self.config.block_colors_rgb)
        random.Random(layout.seed or 0).shuffle(palette)
        return TaskVisuals(
            cuboids=(VisualCuboid(
                (layout.parameters["tower_x_env_m"], layout.parameters["tower_y_env_m"], context.table_top_z_m + 0.0002),
                (self.config.region_width_m, self.config.region_width_m, 0.0002),
                (0.0, 0.0, 0.0, 1.0), self.config.region_color_rgb,
            ),),
            asset_colors=dict(zip(self.assets, palette[:len(self.assets)], strict=True)),
            assistance_cuboids=(height_rulers(
                layout, {name: self.metadata[name].size for name in self.assets},
                context.table_top_z_m, self.config.ruler,
            ) if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED else ()),
        )

    def expert(self, scene: SceneConfig, layout: TaskLayout) -> Iterator[SkillRequest]:
        height_cm = round(layout.parameters["target_height_m"] * 100)
        combination = min(self.combinations(tuple(self.assets))[height_cm], key=lambda names: (len(names), max(self.metadata[name].size[2] for name in names)))
        support_z_env_m = scene.table.position_m[2] + scene.table.size_m[2] / 2
        approach_distance_m = scene.manipulation.place_approach_distance_m
        for name in sorted(combination, key=lambda name: self.metadata[name].size[2], reverse=True):
            height_m = self.metadata[name].size[2]
            target_object_pose_env = Pose(
                (layout.parameters["tower_x_env_m"], layout.parameters["tower_y_env_m"], support_z_env_m + height_m / 2),
                (0.0, 0.0, 0.0, 1.0),
            )
            yield Pick(name, "auto", target_object_pose_env=target_object_pose_env, target_approach_distance_m=approach_distance_m)
            yield Transport(name, "auto", Pose(offset_z_env(target_object_pose_env.position_m, approach_distance_m), target_object_pose_env.orientation_xyzw))
            yield Place(name, "auto", target_object_pose_env)
            yield Zero("auto")
            support_z_env_m += height_m
