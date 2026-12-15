"""Place identical objects at specified distances along a visible line."""

import math
import random
from dataclasses import dataclass
from typing import Self

import torch
from pydantic import Field, model_validator
from torch import Tensor

from robometricx.config.base import (
    FrozenModel,
    Position2,
    Position3,
    PositiveFloat,
    UnitIntervalFloat,
)
from robometricx.skills.geometry import quaternion_xyzw_from_rpy
from robometricx.tasks.common.answers import AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation,
    EvaluationResult,
    EvaluatorObservation,
    LayoutParameters,
    ObjectOrientations,
    ObjectPositions,
    ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.numeric_qa import QAToleranceConfig
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid

from .rulers import LinearRulerConfig, linear_ruler


class EqualSpacingVisualConfig(FrozenModel):
    line_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    start_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    ruler: LinearRulerConfig
    line_width_m: PositiveFloat
    line_thickness_m: PositiveFloat
    line_z_offset_m: PositiveFloat
    start_size_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    start_z_offset_m: PositiveFloat
    arrow_offset_m: PositiveFloat
    arrow_length_m: PositiveFloat


class EqualSpacingQAConfig(QAToleranceConfig):
    position_tolerance_m: PositiveFloat


class EqualSpacingTaskConfig(TaskConfig):
    spacing_values_m: tuple[PositiveFloat, ...] = Field(min_length=1)
    line_start_x_range_env_m: Position2
    line_y_range_env_m: Position2
    line_length_range_m: tuple[PositiveFloat, PositiveFloat]
    source_x_range_env_m: Position2
    source_y_range_env_m: Position2
    reference_point_object_m: Position3
    target_tolerance_m: PositiveFloat
    spacing_tolerance_m: PositiveFloat
    visuals: EqualSpacingVisualConfig
    qa: EqualSpacingQAConfig | None = None

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        if EvaluationMode.QA in self.instructions and self.qa is None:
            raise ValueError('QA instructions require QA scoring settings')
        for name in (
            "line_start_x_range_env_m", "line_y_range_env_m", "line_length_range_m",
            "source_x_range_env_m", "source_y_range_env_m",
        ):
            lower, upper = getattr(self, name)
            if lower > upper:
                raise ValueError(f"{name} must be ordered")
        if len(set(self.spacing_values_m)) != len(self.spacing_values_m):
            raise ValueError("spacing values must be unique")
        return self


def _rotate(q: Tensor, vector: Tensor) -> Tensor:
    xyz = q[..., :3].expand_as(vector)
    uv = torch.cross(xyz, vector, dim=-1)
    return vector + 2 * (q[..., 3:4] * uv + torch.cross(xyz, uv, dim=-1))


@dataclass(frozen=True, slots=True)
class EqualSpacingGoal:
    object_names: tuple[str, ...]
    object_size_m: tuple[float, float, float]
    reference_point_object_m: tuple[float, float, float]
    config: EqualSpacingTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions": ObjectPositions(self.object_names),
            "orientations": ObjectOrientations(self.object_names),
            "parameters": LayoutParameters(("line_start_x_env_m", "line_y_env_m", "spacing_m")),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        object_positions_env_m = observation["positions"]
        object_orientations_env_xyzw = observation["orientations"]
        parameters = observation["parameters"]
        count = len(self.object_names)
        batch = object_positions_env_m.shape[0]
        if (
            object_positions_env_m.shape != (batch, count, 3)
            or object_orientations_env_xyzw.shape != (batch, count, 4)
            or parameters.shape != (batch, 3)
        ):
            raise ValueError("invalid equal-spacing evaluator observation shapes")

        orientation_norm = torch.linalg.vector_norm(object_orientations_env_xyzw, dim=-1, keepdim=True)
        object_orientations_env_xyzw = object_orientations_env_xyzw / orientation_norm.clamp_min(1e-8)
        reference_points_object_m = object_positions_env_m.new_tensor(self.reference_point_object_m).expand(batch, count, 3)
        center_positions_env_m = object_positions_env_m + _rotate(object_orientations_env_xyzw, reference_points_object_m)
        order = center_positions_env_m[..., 0].argsort(dim=1)

        def sorted_values(value: Tensor) -> Tensor:
            if value.ndim == 2:
                return value.gather(1, order)
            return value.gather(1, order.unsqueeze(-1).expand(-1, -1, value.shape[-1]))

        center_positions_env_m = sorted_values(center_positions_env_m)
        orientation_norm = sorted_values(orientation_norm.squeeze(-1))
        offsets = parameters[:, 2:3] * torch.arange(count, device=parameters.device)
        targets = torch.stack((parameters[:, 0:1] + offsets, parameters[:, 1:2].expand(-1, count)), dim=-1)
        target_error = torch.linalg.vector_norm(center_positions_env_m[..., :2] - targets, dim=-1)
        spacing_error = center_positions_env_m[:, 1:, 0] - center_positions_env_m[:, :-1, 0] - parameters[:, 2:3]
        target_tolerance = self.config.target_tolerance_m + torch.finfo(center_positions_env_m.dtype).eps
        spacing_tolerance = self.config.spacing_tolerance_m + torch.finfo(center_positions_env_m.dtype).eps
        aligned = (target_error <= target_tolerance) & (orientation_norm > 1e-8)
        spaced = spacing_error.abs() <= spacing_tolerance
        success = aligned.all(dim=1) & spaced.all(dim=1)
        return {
            "target_error": target_error, "spacing_error": spacing_error,
            "aligned": aligned, "spaced": spaced, "success": success,
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not torch.isfinite(value).all() for value in observation.values()):
            return EvaluationResult(success=False, progress=0.0, failure_reason="Non-finite observation",
                                    metrics={})
        values = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        success = bool(values["success"][0].item())
        aligned_count = int(values["aligned"][0].sum().item())
        spaced_count = int(values["spaced"][0].sum().item())
        target_errors = values["target_error"][0].tolist()
        spacing_errors = values["spacing_error"][0].tolist()
        metrics = {
            "aligned_count": float(aligned_count),
            **{f"target_error_{index}_m": error for index, error in enumerate(target_errors)},
            **{f"spacing_error_{index}_m": error for index, error in enumerate(spacing_errors)},
        }
        return EvaluationResult(
            success=success, progress=(aligned_count + spaced_count) / (2 * len(self.object_names) - 1), metrics=metrics,
            failure_reason=None if success else "Target position or spacing exceeds tolerance",
        )


class EqualSpacingTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        orientations_env_xyzw = observation["orientations"]
        norms = orientations_env_xyzw.norm(dim=-1)
        unit = orientations_env_xyzw / norms.unsqueeze(-1).clamp_min(1e-8)
        up_dot = 1 - 2 * (unit[:, 0].square() + unit[:, 1].square())
        upright = (norms > 1e-8) & orientations_env_xyzw.isfinite().all(-1) & (up_dot >= math.cos(math.radians(5)))
        return {name: {"upright": bool(passed)} for name, passed
                in zip(self.goal.object_names, upright, strict=True)}

    config: EqualSpacingTaskConfig
    objects: RigidObjects
    goal: EqualSpacingGoal

    def __init__(self, config: EqualSpacingTaskConfig, objects: RigidObjects) -> None:
        assets = tuple(objects.assets.values())
        if len(assets) < 2:
            raise ValueError("equal spacing requires at least two objects")
        first = assets[0]
        if any(
            asset.usd_path != first.usd_path or asset.scale != first.scale
            or asset.metadata_path != first.metadata_path or asset.kinematic
            for asset in assets
        ):
            raise ValueError("equal spacing requires identical dynamic objects")
        size_m = objects.metadata[first.name].size
        radius_m = math.hypot(*size_m[:2]) / 2
        if 2 * radius_m + config.layout.minimum_object_gap_m > min(config.spacing_values_m):
            raise ValueError("objects do not fit the minimum spacing with the configured clearance")
        if config.line_length_range_m[0] < (len(assets) - 1) * max(config.spacing_values_m) + radius_m:
            raise ValueError("the shortest line must contain every target")
        point_object_m = tuple(
            coordinate * scale for coordinate, scale in zip(config.reference_point_object_m, first.scale, strict=True)
        )
        goal_type = EqualSpacingGoal
        if config.evaluation.mode == EvaluationMode.QA:
            from .qa import EqualSpacingQAGoal
            goal_type = EqualSpacingQAGoal
        super().__init__(
            task_id=config.task, config=config, objects=objects,
            goal=goal_type(tuple(objects.assets), size_m, point_object_m, config),
        )

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        size_m = self.goal.object_size_m
        radius_m = math.hypot(*size_m[:2]) / 2
        gap_m = self.config.layout.minimum_object_gap_m
        for _ in range(self.config.layout.layout_sampling_attempts):
            line_start_x_env_m = rng.uniform(*self.config.line_start_x_range_env_m)
            line_y_env_m = rng.uniform(*self.config.line_y_range_env_m)
            line_length_m = rng.uniform(*self.config.line_length_range_m)
            assets = {}
            for name in self.goal.object_names:
                for _ in range(self.config.layout.sampling_attempts_per_object):
                    x_env_m = rng.uniform(*self.config.source_x_range_env_m)
                    y_env_m = rng.uniform(*self.config.source_y_range_env_m)
                    if abs(y_env_m - line_y_env_m) < 2 * radius_m + gap_m:
                        continue
                    if any(math.hypot(x_env_m - p.position_m[0], y_env_m - p.position_m[1]) < 2 * radius_m + gap_m for p in assets.values()):
                        continue
                    assets[name] = AssetPlacement(
                        position_m=(x_env_m, y_env_m, context.table_top_z_m + size_m[2] / 2 + self.config.layout.spawn_clearance_m),
                        orientation_xyzw=quaternion_xyzw_from_rpy(0.0, 0.0, rng.uniform(-math.pi, math.pi)),
                    )
                    break
                else:
                    break
            if len(assets) != len(self.goal.object_names):
                continue
            layout = TaskLayout(task_id=self.task_id, seed=seed, assets=assets, parameters={
                "line_start_x_env_m": line_start_x_env_m, "line_y_env_m": line_y_env_m,
                "line_length_m": line_length_m, "spacing_m": rng.choice(self.config.spacing_values_m),
            })
            try:
                self.validate_layout(context, layout)
            except ValueError:
                continue
            return layout
        raise RuntimeError(f"Could not sample an equal-spacing layout for seed {seed}")

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state or set(layout.parameters) != {"line_start_x_env_m", "line_y_env_m", "line_length_m", "spacing_m"}:
            raise ValueError("equal-spacing layouts require line and spacing parameters")
        config = self.config
        for name, bounds in (
            ("line_start_x_env_m", config.line_start_x_range_env_m),
            ("line_y_env_m", config.line_y_range_env_m),
            ("line_length_m", config.line_length_range_m),
        ):
            if not bounds[0] <= layout.parameters[name] <= bounds[1]:
                raise ValueError(f"{name} is outside its configured range")
        if layout.parameters["spacing_m"] not in config.spacing_values_m:
            raise ValueError("spacing is outside its configured values")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        super().validate_layout(context, layout)
        p = layout.parameters
        radius_m = math.hypot(*self.goal.object_size_m[:2]) / 2
        if not (
            context.x_range_m[0] + radius_m <= p["line_start_x_env_m"]
            and p["line_start_x_env_m"] + p["line_length_m"] <= context.x_range_m[1]
            and context.y_range_m[0] + radius_m <= p["line_y_env_m"] <= context.y_range_m[1] - radius_m
        ):
            raise ValueError("the line and its targets must fit in the placement area")
        for placement in layout.assets.values():
            x_env_m, y_env_m, _ = placement.position_m
            if not (self.config.source_x_range_env_m[0] <= x_env_m <= self.config.source_x_range_env_m[1]
                    and self.config.source_y_range_env_m[0] <= y_env_m <= self.config.source_y_range_env_m[1]):
                raise ValueError("object is outside the source region")
            if abs(y_env_m - p["line_y_env_m"]) < 2 * radius_m + self.config.layout.minimum_object_gap_m:
                raise ValueError("source objects must leave the target region clear")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        parameters = {
            'object_count': len(self.goal.object_names),
            'spacing_cm': AnswerUnit.LENGTH.format(layout.parameters["spacing_m"]),
            'spacing_tolerance_cm': AnswerUnit.LENGTH.format(self.config.spacing_tolerance_m),
            'target_tolerance_cm': AnswerUnit.LENGTH.format(self.config.target_tolerance_m),
        }
        if self.config.qa is not None:
            parameters['qa_tolerance_cm'] = AnswerUnit.LENGTH.format(self.config.qa.position_tolerance_m)
        return self.instruction.format(**parameters)

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        style = self.config.visuals
        p = layout.parameters
        x_env_m, y_env_m, length_m = p["line_start_x_env_m"], p["line_y_env_m"], p["line_length_m"]
        z_env_m = context.table_top_z_m + style.line_z_offset_m
        identity = (0.0, 0.0, 0.0, 1.0)
        return TaskVisuals(cuboids=(
            VisualCuboid((x_env_m + length_m / 2, y_env_m, z_env_m), (length_m, style.line_width_m, style.line_thickness_m), identity, style.line_color),
            VisualCuboid((x_env_m, y_env_m, z_env_m + style.start_z_offset_m), style.start_size_m, identity, style.start_color),
            VisualCuboid((x_env_m + length_m - style.arrow_offset_m, y_env_m - style.arrow_offset_m, z_env_m), (style.arrow_length_m, style.line_width_m, style.line_thickness_m), quaternion_xyzw_from_rpy(0, 0, math.pi / 4), style.line_color),
            VisualCuboid((x_env_m + length_m - style.arrow_offset_m, y_env_m + style.arrow_offset_m, z_env_m), (style.arrow_length_m, style.line_width_m, style.line_thickness_m), quaternion_xyzw_from_rpy(0, 0, -math.pi / 4), style.line_color),
        ), assistance_cuboids=(linear_ruler(
            (x_env_m, y_env_m, context.table_top_z_m), length_m,
            style.ruler,
        )
                              if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED else ()))
