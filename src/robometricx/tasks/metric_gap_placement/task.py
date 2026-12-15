"""Place two objects at measured surface gaps around a fixed reference."""

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

import torch
from pydantic import model_validator
from torch import Tensor

from robometricx.config.base import (
    FrozenModel,
    Name,
    Position2,
    PositiveFloat,
    UnitIntervalFloat,
)
from robometricx.config.models.scene import SceneConfig
from robometricx.skills.geometry import offset_z_env, quaternion_xyzw_from_rpy
from robometricx.tasks.common.answers import AnswerUnit
from robometricx.skills.models import Pick, Place, Pose, SkillRequest, Transport, Zero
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

PARAMETERS = (
    "reference_x_env_m",
    "line_y_env_m",
    "line_length_m",
    "left_gap_m",
    "right_gap_m",
)

class GapVisualConfig(FrozenModel):
    ruler: LinearRulerConfig
    line_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    line_border_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    line_z_offset_m: PositiveFloat
    line_width_m: PositiveFloat
    line_border_width_m: PositiveFloat
    line_border_depth_offset_m: PositiveFloat
    line_thickness_m: PositiveFloat
    arrow_offset_m: PositiveFloat
    arrow_length_m: PositiveFloat
    arrow_width_m: PositiveFloat

    @model_validator(mode="after")
    def validate_border(self) -> Self:
        if self.line_border_width_m <= self.line_width_m:
            raise ValueError("Line border must be wider than the line")
        if self.line_border_depth_offset_m >= self.line_z_offset_m:
            raise ValueError("Line border must remain above the tabletop")
        return self


class MetricGapQAConfig(QAToleranceConfig):
    reference_tolerance_m: PositiveFloat


class MetricGapPlacementTaskConfig(TaskConfig):
    reference_name: Name
    left_name: Name
    right_name: Name
    left_gap_range_m: tuple[PositiveFloat, PositiveFloat]
    right_gap_range_m: tuple[PositiveFloat, PositiveFloat]
    gap_tolerance_m: PositiveFloat
    lateral_tolerance_m: PositiveFloat
    reference_x_range_env_m: Position2
    line_y_range_env_m: Position2
    line_length_range_m: tuple[PositiveFloat, PositiveFloat]
    left_source_x_range_env_m: Position2
    right_source_x_range_env_m: Position2
    source_y_range_env_m: Position2
    visuals: GapVisualConfig
    qa: MetricGapQAConfig | None = None

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        if EvaluationMode.QA in self.instructions and self.qa is None:
            raise ValueError('QA instructions require QA scoring settings')
        if len({self.reference_name, self.left_name, self.right_name}) != 3:
            raise ValueError("reference, left, and right block names must be distinct")
        for name in (
            "reference_x_range_env_m",
            "line_y_range_env_m",
            "line_length_range_m",
            "left_source_x_range_env_m",
            "right_source_x_range_env_m",
            "source_y_range_env_m",
        ):
            lower, upper = getattr(self, name)
            if lower > upper:
                raise ValueError(f"{name} must be ordered")
        for name in ("left_gap_range_m", "right_gap_range_m"):
            lower, upper = getattr(self, name)
            if lower > upper:
                raise ValueError(f"{name} must be ordered")
            if lower <= self.gap_tolerance_m:
                raise ValueError(f"{name} must exceed gap_tolerance_m")
        return self


def _target_centers(
    reference_x_env_m: float,
    reference_size_m: tuple[float, float, float],
    left_inner_extent_m: float,
    right_inner_extent_m: float,
    left_gap_m: float,
    right_gap_m: float,
) -> tuple[float, float]:
    left_x_env_m = (
        reference_x_env_m - reference_size_m[0] / 2.0 - left_gap_m - left_inner_extent_m
    )
    right_x_env_m = (
        reference_x_env_m + reference_size_m[0] / 2.0 + right_gap_m + right_inner_extent_m
    )
    return left_x_env_m, right_x_env_m


def _surface_vertices(objects: RigidObjects, name: str) -> tuple[tuple[float, float, float], ...]:
    from scipy.spatial import ConvexHull

    vertices = objects.collision_mesh(name).vertices_m
    return tuple(map(tuple, vertices[ConvexHull(vertices).vertices].tolist()))


@dataclass(frozen=True, slots=True)
class MetricGapPlacementGoal:
    reference_name: str
    left_name: str
    right_name: str
    reference_size_m: tuple[float, float, float]
    left_size_m: tuple[float, float, float]
    right_size_m: tuple[float, float, float]
    left_vertices_object_m: tuple[tuple[float, float, float], ...]
    right_vertices_object_m: tuple[tuple[float, float, float], ...]
    config: MetricGapPlacementTaskConfig

    @property
    def left_inner_extent_m(self) -> float:
        return max(vertex[0] for vertex in self.left_vertices_object_m)

    @property
    def right_inner_extent_m(self) -> float:
        return -min(vertex[0] for vertex in self.right_vertices_object_m)

    def observation_sources(
        self, context: PlacementContext,
    ) -> dict[str, ObservationSource]:
        return {
            "positions": ObjectPositions(
                (self.reference_name, self.left_name, self.right_name),
            ),
            "orientations": ObjectOrientations((self.left_name, self.right_name)),
            "parameters": LayoutParameters(PARAMETERS),
        }

    @staticmethod
    def projected_x_bounds(
        vertices_object_m: tuple[tuple[float, float, float], ...], orientation_xyzw: Tensor,
    ) -> tuple[Tensor, Tensor]:
        x, y, z, w = orientation_xyzw.unbind(-1)
        axis_x_env = torch.stack((1 - 2 * (y * y + z * z),
                                  2 * (x * y - w * z), 2 * (x * z + w * y)), dim=-1)
        projected = axis_x_env @ orientation_xyzw.new_tensor(vertices_object_m).T
        return projected.amin(dim=-1), projected.amax(dim=-1)

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        positions = observation["positions"]
        orientations = observation["orientations"]
        parameters = observation["parameters"]
        batch = positions.shape[0]
        if (
            positions.shape != (batch, 3, 3)
            or orientations.shape != (batch, 2, 4)
            or parameters.shape != (batch, len(PARAMETERS))
        ):
            raise ValueError("invalid metric-gap evaluator observation shapes")

        orientation_norm = torch.linalg.vector_norm(orientations, dim=-1)
        unit_orientations = orientations / orientation_norm.clamp_min(
            torch.finfo(positions.dtype).eps,
        ).unsqueeze(-1)

        reference_position_env_m = positions[:, 0, :]
        left_position_env_m = positions[:, 1, :]
        right_position_env_m = positions[:, 2, :]
        line_y_env_m = parameters[:, 1]
        left_target_gap_m = parameters[:, 3]
        right_target_gap_m = parameters[:, 4]

        reference_half_x_m = self.reference_size_m[0] / 2.0
        _, left_inner_x_m = self.projected_x_bounds(self.left_vertices_object_m, unit_orientations[:, 0])
        right_inner_x_m, _ = self.projected_x_bounds(self.right_vertices_object_m, unit_orientations[:, 1])
        left_gap_m = (
            reference_position_env_m[:, 0]
            - left_position_env_m[:, 0]
            - reference_half_x_m
            - left_inner_x_m
        )
        right_gap_m = (
            right_position_env_m[:, 0]
            - reference_position_env_m[:, 0]
            - reference_half_x_m
            + right_inner_x_m
        )
        left_gap_error_m = (left_gap_m - left_target_gap_m).abs()
        right_gap_error_m = (right_gap_m - right_target_gap_m).abs()
        left_lateral_m = (left_position_env_m[:, 1] - line_y_env_m).abs()
        right_lateral_m = (right_position_env_m[:, 1] - line_y_env_m).abs()

        epsilon = torch.finfo(positions.dtype).eps
        finite = (
            torch.isfinite(positions).all(dim=-1).all(dim=-1)
            & torch.isfinite(orientations).all(dim=-1).all(dim=-1)
            & torch.isfinite(parameters).all(dim=-1)
            & (orientation_norm > epsilon).all(dim=-1)
        )
        left_ok = left_gap_error_m <= self.config.gap_tolerance_m + epsilon
        right_ok = right_gap_error_m <= self.config.gap_tolerance_m + epsilon
        left_lateral_ok = left_lateral_m <= self.config.lateral_tolerance_m + epsilon
        right_lateral_ok = right_lateral_m <= self.config.lateral_tolerance_m + epsilon
        success = (
            finite
            & left_ok & right_ok
            & left_lateral_ok & right_lateral_ok
        )
        return {
            "success": success,
            "left_gap_m": left_gap_m,
            "right_gap_m": right_gap_m,
            "left_gap_error_m": left_gap_error_m,
            "right_gap_error_m": right_gap_error_m,
            "left_lateral_m": left_lateral_m,
            "right_lateral_m": right_lateral_m,
            "left_ok": left_ok,
            "right_ok": right_ok,
            "left_lateral_ok": left_lateral_ok,
            "right_lateral_ok": right_lateral_ok,
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not torch.isfinite(value).all() for value in observation.values()):
            return EvaluationResult(
                success=False,
                progress=0.0,
                failure_reason="Non-finite metric-gap observation",
                metrics={},
            )
        values = self._measure({
            name: value.unsqueeze(0) for name, value in observation.items()
        })
        success = bool(values["success"][0].item())
        flags = (
            values["left_ok"][0],
            values["right_ok"][0],
            values["left_lateral_ok"][0],
            values["right_lateral_ok"][0],
        )
        progress = sum(bool(flag.item()) for flag in flags) / len(flags)
        metrics = {
            "left_gap_m": float(values["left_gap_m"][0].item()),
            "right_gap_m": float(values["right_gap_m"][0].item()),
            "left_gap_error_m": float(values["left_gap_error_m"][0].item()),
            "right_gap_error_m": float(values["right_gap_error_m"][0].item()),
            "left_lateral_error_m": float(values["left_lateral_m"][0].item()),
            "right_lateral_error_m": float(values["right_lateral_m"][0].item()),
            "left_gap_ok": float(values["left_ok"][0].item()),
            "right_gap_ok": float(values["right_ok"][0].item()),
            "left_lateral_ok": float(values["left_lateral_ok"][0].item()),
            "right_lateral_ok": float(values["right_lateral_ok"][0].item()),
        }
        return EvaluationResult(
            success=success,
            progress=progress,
            metrics=metrics,
            failure_reason=None if success else (
                "Both objects must satisfy the gap and lateral conditions"
            ),
        )


class MetricGapPlacementTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        orientations_env_xyzw = observation["orientations"]
        norms = orientations_env_xyzw.norm(dim=-1)
        unit = orientations_env_xyzw / norms.unsqueeze(-1).clamp_min(1e-8)
        up_dot = 1 - 2 * (unit[:, 0].square() + unit[:, 1].square())
        upright = (norms > 1e-8) & orientations_env_xyzw.isfinite().all(-1) & (up_dot >= math.cos(math.radians(5)))
        return {name: {"upright": bool(passed)} for name, passed
                in zip((self.goal.left_name, self.goal.right_name), upright, strict=True)}

    config: MetricGapPlacementTaskConfig
    objects: RigidObjects
    goal: MetricGapPlacementGoal

    def __init__(
        self, config: MetricGapPlacementTaskConfig, objects: RigidObjects,
    ) -> None:
        expected_names = {config.reference_name, config.left_name, config.right_name}
        if set(objects.assets) != expected_names:
            raise ValueError(
                "metric gap placement requires exactly the configured three objects",
            )
        if not objects.assets[config.reference_name].kinematic:
            raise ValueError("the reference block must be kinematic")
        if (
            objects.assets[config.left_name].kinematic
            or objects.assets[config.right_name].kinematic
        ):
            raise ValueError("the left and right objects must be dynamic")
        reference_size_m = objects.metadata[config.reference_name].size
        left_size_m = objects.metadata[config.left_name].size
        right_size_m = objects.metadata[config.right_name].size
        outer_half_m = max(
            reference_size_m[0] / 2.0 + config.left_gap_range_m[1] + left_size_m[0] / 2.0,
            reference_size_m[0] / 2.0 + config.right_gap_range_m[1] + right_size_m[0] / 2.0,
        )
        minimum_line_length_m = 2.0 * (
            outer_half_m + config.gap_tolerance_m + config.lateral_tolerance_m
        )
        if config.line_length_range_m[0] < minimum_line_length_m:
            raise ValueError(
                "the white line must cover both target blocks and the configured gaps",
            )
        goal_type = MetricGapPlacementGoal
        if config.evaluation.mode == EvaluationMode.QA:
            from .qa import MetricGapQAGoal
            goal_type = MetricGapQAGoal
        super().__init__(
            task_id=config.task,
            config=config,
            objects=objects,
            goal=goal_type(
                reference_name=config.reference_name,
                left_name=config.left_name,
                right_name=config.right_name,
                reference_size_m=reference_size_m,
                left_size_m=left_size_m,
                right_size_m=right_size_m,
                left_vertices_object_m=_surface_vertices(objects, config.left_name),
                right_vertices_object_m=_surface_vertices(objects, config.right_name),
                config=config,
            ),
        )

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        config = self.config
        reference_size_m = self.goal.reference_size_m
        left_size_m = self.goal.left_size_m
        right_size_m = self.goal.right_size_m
        reference_radius_m = math.hypot(*reference_size_m[:2]) / 2.0
        source_radii_m = {
            config.left_name: math.hypot(*left_size_m[:2]) / 2.0,
            config.right_name: math.hypot(*right_size_m[:2]) / 2.0,
        }
        gap_m = config.layout.minimum_object_gap_m
        for _ in range(config.layout.layout_sampling_attempts):
            reference_x_env_m = rng.uniform(*config.reference_x_range_env_m)
            line_y_env_m = rng.uniform(*config.line_y_range_env_m)
            line_length_m = rng.uniform(*config.line_length_range_m)
            left_gap_m = AnswerUnit.LENGTH.quantize(rng.uniform(*config.left_gap_range_m))
            right_gap_m = AnswerUnit.LENGTH.quantize(rng.uniform(*config.right_gap_range_m))
            left_target_x_env_m, right_target_x_env_m = _target_centers(
                reference_x_env_m,
                reference_size_m,
                self.goal.left_inner_extent_m,
                self.goal.right_inner_extent_m,
                left_gap_m,
                right_gap_m,
            )
            if not (
                context.x_range_m[0] + left_size_m[0] / 2.0 <= left_target_x_env_m
                and right_target_x_env_m <= context.x_range_m[1] - right_size_m[0] / 2.0
                and context.y_range_m[0] + max(left_size_m[1], right_size_m[1]) / 2.0
                <= line_y_env_m
                <= context.y_range_m[1] - max(left_size_m[1], right_size_m[1]) / 2.0
            ):
                continue
            if not (
                context.x_range_m[0] <= reference_x_env_m - line_length_m / 2.0
                and reference_x_env_m + line_length_m / 2.0 <= context.x_range_m[1]
            ):
                continue

            assets = {
                config.reference_name: AssetPlacement(
                    position_m=(
                        reference_x_env_m,
                        line_y_env_m,
                        context.table_top_z_m
                        + reference_size_m[2] / 2.0
                        + config.layout.spawn_clearance_m,
                    ),
                    orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
                ),
            }
            fixed_clearances = (
                (reference_x_env_m, line_y_env_m, reference_radius_m),
                (left_target_x_env_m, line_y_env_m, source_radii_m[config.left_name]),
                (right_target_x_env_m, line_y_env_m, source_radii_m[config.right_name]),
            )
            complete = True
            for name, size_m, source_x_range_m in (
                (config.left_name, left_size_m, config.left_source_x_range_env_m),
                (config.right_name, right_size_m, config.right_source_x_range_env_m),
            ):
                radius_m = source_radii_m[name]
                placed = False
                for _ in range(config.layout.sampling_attempts_per_object):
                    x_env_m = rng.uniform(*source_x_range_m)
                    y_env_m = rng.uniform(*config.source_y_range_env_m)
                    if abs(y_env_m - line_y_env_m) < radius_m + gap_m:
                        continue
                    if any(
                        math.hypot(x_env_m - fixed_x_env_m, y_env_m - fixed_y_env_m)
                        < radius_m + fixed_radius_m + gap_m
                        for fixed_x_env_m, fixed_y_env_m, fixed_radius_m in fixed_clearances
                    ):
                        continue
                    if any(
                        math.hypot(
                            x_env_m - placement.position_m[0],
                            y_env_m - placement.position_m[1],
                        )
                        < radius_m + source_radii_m[other_name] + gap_m
                        for other_name, placement in assets.items()
                        if other_name in source_radii_m
                    ):
                        continue
                    assets[name] = AssetPlacement(
                        position_m=(
                            x_env_m,
                            y_env_m,
                            context.table_top_z_m
                            + size_m[2] / 2.0
                            + config.layout.spawn_clearance_m,
                        ),
                        orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
                    )
                    placed = True
                    break
                if not placed:
                    complete = False
                    break
            if not complete:
                continue

            layout = TaskLayout(
                task_id=self.task_id,
                seed=seed,
                assets=assets,
                parameters={
                    "reference_x_env_m": reference_x_env_m,
                    "line_y_env_m": line_y_env_m,
                    "line_length_m": line_length_m,
                    "left_gap_m": left_gap_m,
                    "right_gap_m": right_gap_m,
                },
            )
            try:
                self.validate_layout(context, layout)
            except ValueError:
                continue
            return layout
        raise RuntimeError(f"Could not sample a metric-gap layout for seed {seed}")

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state:
            raise ValueError("metric-gap layouts have no joint state")
        if set(layout.parameters) != set(PARAMETERS):
            raise ValueError("metric-gap layouts require line and gap parameters")
        for name, bounds in (
            ("reference_x_env_m", self.config.reference_x_range_env_m),
            ("line_y_env_m", self.config.line_y_range_env_m),
            ("line_length_m", self.config.line_length_range_m),
            ("left_gap_m", self.config.left_gap_range_m),
            ("right_gap_m", self.config.right_gap_range_m),
        ):
            if not bounds[0] <= layout.parameters[name] <= bounds[1]:
                raise ValueError(f"{name} is outside its configured range")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        super().validate_layout(context, layout)
        parameters = layout.parameters
        reference_size_m = self.goal.reference_size_m
        left_size_m = self.goal.left_size_m
        right_size_m = self.goal.right_size_m
        reference_x_env_m = parameters["reference_x_env_m"]
        line_y_env_m = parameters["line_y_env_m"]
        line_length_m = parameters["line_length_m"]
        left_gap_m = parameters["left_gap_m"]
        right_gap_m = parameters["right_gap_m"]
        reference_placement = layout.assets[self.config.reference_name]
        if (
            not math.isclose(
                reference_placement.position_m[0], reference_x_env_m, abs_tol=1e-9,
            )
            or not math.isclose(
                reference_placement.position_m[1], line_y_env_m, abs_tol=1e-9,
            )
            or any(
                not math.isclose(a, b, abs_tol=1e-9)
                for a, b in zip(
                    reference_placement.orientation_xyzw,
                    (0.0, 0.0, 0.0, 1.0),
                    strict=True,
                )
            )
        ):
            raise ValueError(
                "the reference block must sit at the line center with identity orientation",
            )
        left_target_x_env_m, right_target_x_env_m = _target_centers(
            reference_x_env_m,
            reference_size_m,
            self.goal.left_inner_extent_m,
            self.goal.right_inner_extent_m,
            left_gap_m,
            right_gap_m,
        )
        if not (
            context.x_range_m[0] + left_size_m[0] / 2.0 <= left_target_x_env_m
            and right_target_x_env_m <= context.x_range_m[1] - right_size_m[0] / 2.0
            and context.y_range_m[0] + max(left_size_m[1], right_size_m[1]) / 2.0
            <= line_y_env_m
            <= context.y_range_m[1] - max(left_size_m[1], right_size_m[1]) / 2.0
        ):
            raise ValueError("the target blocks must fit inside task_object_placement_area")
        if not (
            context.x_range_m[0] <= reference_x_env_m - line_length_m / 2.0
            and reference_x_env_m + line_length_m / 2.0 <= context.x_range_m[1]
        ):
            raise ValueError("the white line must fit inside task_object_placement_area")

        source_radii_m = {
            self.config.left_name: math.hypot(*left_size_m[:2]) / 2.0,
            self.config.right_name: math.hypot(*right_size_m[:2]) / 2.0,
        }
        fixed_clearances = (
            (
                reference_x_env_m,
                line_y_env_m,
                math.hypot(*reference_size_m[:2]) / 2.0,
            ),
            (left_target_x_env_m, line_y_env_m, source_radii_m[self.config.left_name]),
            (right_target_x_env_m, line_y_env_m, source_radii_m[self.config.right_name]),
        )
        source_x_ranges_m = {
            self.config.left_name: self.config.left_source_x_range_env_m,
            self.config.right_name: self.config.right_source_x_range_env_m,
        }
        for name, radius_m in source_radii_m.items():
            placement = layout.assets[name]
            x_env_m, y_env_m = placement.position_m[:2]
            source_x_range_m = source_x_ranges_m[name]
            if not (
                source_x_range_m[0] <= x_env_m <= source_x_range_m[1]
                and self.config.source_y_range_env_m[0] <= y_env_m
                <= self.config.source_y_range_env_m[1]
            ):
                raise ValueError(f"{name} must start in the source region")
            if abs(y_env_m - line_y_env_m) < (
                radius_m + self.config.layout.minimum_object_gap_m
            ):
                raise ValueError(f"{name} must start clear of the target line")
            if any(
                math.hypot(x_env_m - fixed_x_env_m, y_env_m - fixed_y_env_m)
                < radius_m + fixed_radius_m + self.config.layout.minimum_object_gap_m
                for fixed_x_env_m, fixed_y_env_m, fixed_radius_m in fixed_clearances
            ):
                raise ValueError(
                    f"{name} must start clear of the reference and target blocks",
                )
        left_position_env_m = layout.assets[self.config.left_name].position_m
        right_position_env_m = layout.assets[self.config.right_name].position_m
        if math.dist(left_position_env_m[:2], right_position_env_m[:2]) < (
            sum(source_radii_m.values()) + self.config.layout.minimum_object_gap_m
        ):
            raise ValueError("the source blocks must start clear of each other")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        parameters = {
            'left_gap_cm': AnswerUnit.LENGTH.format(layout.parameters['left_gap_m']),
            'right_gap_cm': AnswerUnit.LENGTH.format(layout.parameters['right_gap_m']),
            'tolerance_cm': AnswerUnit.LENGTH.format(self.config.gap_tolerance_m),
            'line_tolerance_cm': AnswerUnit.LENGTH.format(self.config.lateral_tolerance_m),
        }
        if self.config.qa is not None:
            parameters['qa_tolerance_cm'] = AnswerUnit.LENGTH.format(self.config.qa.reference_tolerance_m)
        return self.instruction.format(**parameters)

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        style = self.config.visuals
        parameters = layout.parameters
        reference_x_env_m = parameters["reference_x_env_m"]
        line_y_env_m = parameters["line_y_env_m"]
        line_length_m = parameters["line_length_m"]
        identity = (0.0, 0.0, 0.0, 1.0)
        line_z_env_m = context.table_top_z_m + style.line_z_offset_m
        line_end_x_env_m = reference_x_env_m + line_length_m / 2.0
        cuboids = [
            VisualCuboid(
                (reference_x_env_m, line_y_env_m, line_z_env_m - style.line_border_depth_offset_m),
                (line_length_m, style.line_border_width_m, style.line_thickness_m),
                identity,
                style.line_border_color,
            ),
            VisualCuboid(
                (reference_x_env_m, line_y_env_m, line_z_env_m),
                (line_length_m, style.line_width_m, style.line_thickness_m),
                identity,
                style.line_color,
            ),
            VisualCuboid(
                (line_end_x_env_m - style.arrow_offset_m, line_y_env_m - style.arrow_offset_m, line_z_env_m),
                (style.arrow_length_m, style.arrow_width_m, style.line_thickness_m),
                quaternion_xyzw_from_rpy(0.0, 0.0, math.pi / 4.0),
                style.line_color,
            ),
            VisualCuboid(
                (line_end_x_env_m - style.arrow_offset_m, line_y_env_m + style.arrow_offset_m, line_z_env_m),
                (style.arrow_length_m, style.arrow_width_m, style.line_thickness_m),
                quaternion_xyzw_from_rpy(0.0, 0.0, -math.pi / 4.0),
                style.line_color,
            ),
        ]
        base_cuboids = tuple(cuboids)
        assistance = ()
        if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED:
            assistance = linear_ruler(
                (reference_x_env_m - line_length_m / 2, line_y_env_m, context.table_top_z_m),
                line_length_m, style.ruler,
            )
        return TaskVisuals(cuboids=base_cuboids, assistance_cuboids=assistance)

    def expert(
        self, scene: SceneConfig, layout: TaskLayout,
    ) -> Iterator[SkillRequest]:
        parameters = layout.parameters
        reference_x_env_m = parameters["reference_x_env_m"]
        line_y_env_m = parameters["line_y_env_m"]
        left_target_x_env_m, right_target_x_env_m = _target_centers(
            reference_x_env_m,
            self.goal.reference_size_m,
            self.goal.left_inner_extent_m,
            self.goal.right_inner_extent_m,
            parameters["left_gap_m"],
            parameters["right_gap_m"],
        )
        table_top_z_m = scene.table.position_m[2] + scene.table.size_m[2] / 2.0
        approach_distance_m = scene.manipulation.place_approach_distance_m
        for name, size_m, target_x_env_m in (
            (self.config.left_name, self.goal.left_size_m, left_target_x_env_m),
            (self.config.right_name, self.goal.right_size_m, right_target_x_env_m),
        ):
            target_pose_env = Pose(
                (
                    target_x_env_m,
                    line_y_env_m,
                    table_top_z_m
                    + size_m[2] / 2.0
                    + self.config.layout.spawn_clearance_m,
                ),
                (0.0, 0.0, 0.0, 1.0),
            )
            yield Pick(
                name,
                "auto",
                target_object_pose_env=target_pose_env,
                target_approach_distance_m=approach_distance_m,
            )
            yield Transport(
                name,
                "auto",
                Pose(
                    offset_z_env(target_pose_env.position_m, approach_distance_m),
                    target_pose_env.orientation_xyzw,
                ),
            )
            yield Place(name, "auto", target_pose_env)
            yield Zero("auto")
