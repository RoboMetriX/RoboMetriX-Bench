"""Place a bottle by two anchor distances and the side of their line."""

import math
import random
from dataclasses import dataclass
from typing import Literal, Self

import torch
from pydantic import model_validator
from torch import Tensor

from robometricx.config.base import (
    FrozenModel,
    Position2,
    PositiveFloat,
    PositiveInt,
    UnitIntervalFloat,
)
from robometricx.skills.geometry import quaternion_xyzw_from_rpy
from robometricx.tasks.common.answers import AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation,
    EvaluationResult,
    EvaluatorObservation,
    LayoutParameters,
    ObjectPositions,
    ObjectOrientations,
    ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.numeric_qa import QAToleranceConfig
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid


SIDE_SIGNS = {"left": 1.0, "right": -1.0}
_LAYOUT_PARAMETER_NAMES = (
    "red_anchor_x_env_m",
    "red_anchor_y_env_m",
    "blue_anchor_x_env_m",
    "blue_anchor_y_env_m",
    "red_distance_m",
    "blue_distance_m",
    "target_x_env_m",
    "target_y_env_m",
)


class RadialRulerConfig(FrozenModel):
    segments: PositiveInt
    label_interval_cm: PositiveInt
    minor_width_m: PositiveFloat
    major_width_m: PositiveFloat
    thickness_m: PositiveFloat
    ring_z_offsets_m: tuple[PositiveFloat, PositiveFloat]
    red_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    red_minor_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    blue_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    blue_minor_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    label_height_m: PositiveFloat
    label_spacing_m: PositiveFloat
    label_padding_m: PositiveFloat
    label_stroke_width_m: PositiveFloat
    label_z_offset_m: PositiveFloat
    label_gap_m: PositiveFloat
    label_background_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    label_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]

    @model_validator(mode="after")
    def validate_segments(self) -> Self:
        if self.segments < 3:
            raise ValueError("ruler segments must be at least 3")
        return self


class AnchorMarkersConfig(FrozenModel):
    line_z_offset_m: PositiveFloat
    marker_z_offset_m: PositiveFloat
    line_width_m: PositiveFloat
    thickness_m: PositiveFloat
    marker_size_m: PositiveFloat
    line_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    red_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    blue_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]


class TwoAnchorQAConfig(QAToleranceConfig):
    reference_tolerance_m: PositiveFloat


class TwoAnchorPlacementTaskConfig(TaskConfig):
    red_anchor_x_range_env_m: Position2
    red_anchor_y_range_env_m: Position2
    blue_anchor_x_range_env_m: Position2
    blue_anchor_y_range_env_m: Position2
    red_distance_range_m: tuple[PositiveFloat, PositiveFloat]
    blue_distance_range_m: tuple[PositiveFloat, PositiveFloat]
    side: Literal["left", "right"]
    distance_tolerance_m: PositiveFloat
    source_x_range_env_m: Position2
    source_y_range_env_m: Position2
    ruler: RadialRulerConfig
    markers: AnchorMarkersConfig
    qa: TwoAnchorQAConfig | None = None

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        if EvaluationMode.QA in self.instructions and self.qa is None:
            raise ValueError('QA instructions require QA scoring settings')
        for name in (
            "red_anchor_x_range_env_m",
            "red_anchor_y_range_env_m",
            "blue_anchor_x_range_env_m",
            "blue_anchor_y_range_env_m",
            "red_distance_range_m",
            "blue_distance_range_m",
            "source_x_range_env_m",
            "source_y_range_env_m",
        ):
            lower, upper = getattr(self, name)
            if lower > upper:
                raise ValueError(f"{name} must be ordered")
        if self.distance_tolerance_m >= min(
            self.red_distance_range_m[0], self.blue_distance_range_m[0],
        ):
            raise ValueError("distance tolerance must be smaller than both distance ranges")
        return self


def _two_anchor_target(
    red_position_env_xy_m: tuple[float, float],
    blue_position_env_xy_m: tuple[float, float],
    red_distance_m: float,
    blue_distance_m: float,
    side_sign: float,
) -> tuple[float, float]:
    delta_x_m = blue_position_env_xy_m[0] - red_position_env_xy_m[0]
    delta_y_m = blue_position_env_xy_m[1] - red_position_env_xy_m[1]
    anchor_distance_m = math.hypot(delta_x_m, delta_y_m)
    if not (
        abs(red_distance_m - blue_distance_m)
        < anchor_distance_m
        < red_distance_m + blue_distance_m
    ):
        raise ValueError("anchor distance must satisfy the strict two-circle intersection inequality")
    along_m = (
        red_distance_m**2 - blue_distance_m**2 + anchor_distance_m**2
    ) / (2.0 * anchor_distance_m)
    offset_m = math.sqrt(red_distance_m**2 - along_m**2)
    unit_x = delta_x_m / anchor_distance_m
    unit_y = delta_y_m / anchor_distance_m
    midpoint_x_m = red_position_env_xy_m[0] + along_m * unit_x
    midpoint_y_m = red_position_env_xy_m[1] + along_m * unit_y
    normal_x = -unit_y
    normal_y = unit_x
    return (
        midpoint_x_m + side_sign * offset_m * normal_x,
        midpoint_y_m + side_sign * offset_m * normal_y,
    )


@dataclass(frozen=True, slots=True)
class TwoAnchorGoal:
    object_name: str
    side_sign: float
    config: TwoAnchorPlacementTaskConfig

    def observation_sources(
        self, context: PlacementContext,
    ) -> dict[str, ObservationSource]:
        return {
            "object_positions_m": ObjectPositions((self.object_name,)),
            "orientations": ObjectOrientations((self.object_name,)),
            "parameters": LayoutParameters(_LAYOUT_PARAMETER_NAMES),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        object_positions_env_m = observation["object_positions_m"]
        parameters = observation["parameters"]
        batch = object_positions_env_m.shape[0]
        if (
            object_positions_env_m.shape != (batch, 1, 3)
            or parameters.shape != (batch, len(_LAYOUT_PARAMETER_NAMES))
        ):
            raise ValueError("invalid two-anchor evaluator observation shapes")

        object_position_env_xy_m = object_positions_env_m[:, 0, :2]
        (
            red_x_env_m,
            red_y_env_m,
            blue_x_env_m,
            blue_y_env_m,
            red_target_distance_m,
            blue_target_distance_m,
            target_x_env_m,
            target_y_env_m,
        ) = parameters.unbind(dim=-1)
        red_position_env_xy_m = torch.stack((red_x_env_m, red_y_env_m), dim=-1)
        blue_position_env_xy_m = torch.stack((blue_x_env_m, blue_y_env_m), dim=-1)
        target_position_env_xy_m = torch.stack((target_x_env_m, target_y_env_m), dim=-1)

        red_distance_m = torch.linalg.vector_norm(
            object_position_env_xy_m - red_position_env_xy_m, dim=-1,
        )
        blue_distance_m = torch.linalg.vector_norm(
            object_position_env_xy_m - blue_position_env_xy_m, dim=-1,
        )
        red_error_m = (red_distance_m - red_target_distance_m).abs()
        blue_error_m = (blue_distance_m - blue_target_distance_m).abs()
        line_env_xy_m = blue_position_env_xy_m - red_position_env_xy_m
        relative_env_xy_m = object_position_env_xy_m - red_position_env_xy_m
        cross_env_m2 = (
            line_env_xy_m[:, 0] * relative_env_xy_m[:, 1]
            - line_env_xy_m[:, 1] * relative_env_xy_m[:, 0]
        )
        side_ok = cross_env_m2 * self.side_sign > 0
        target_error_m = torch.linalg.vector_norm(
            object_position_env_xy_m - target_position_env_xy_m, dim=-1,
        )
        finite = (
            torch.isfinite(object_positions_env_m).all(dim=-1).all(dim=-1)
            & torch.isfinite(parameters).all(dim=-1)
        )
        epsilon = torch.finfo(object_position_env_xy_m.dtype).eps
        red_ok = red_error_m <= self.config.distance_tolerance_m + epsilon
        blue_ok = blue_error_m <= self.config.distance_tolerance_m + epsilon
        return {
            "success": finite & red_ok & blue_ok & side_ok,
            "red_ok": red_ok,
            "blue_ok": blue_ok,
            "side_ok": side_ok,
            "red_distance_m": red_distance_m,
            "blue_distance_m": blue_distance_m,
            "red_target_distance_m": red_target_distance_m,
            "blue_target_distance_m": blue_target_distance_m,
            "red_error_m": red_error_m,
            "blue_error_m": blue_error_m,
            "target_error_m": target_error_m,
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not torch.isfinite(observation[name]).all() for name in ("object_positions_m", "parameters")):
            return EvaluationResult(
                success=False, progress=0.0,
                failure_reason="Non-finite two-anchor observation",
            )
        values = self._measure({
            name: value.unsqueeze(0) for name, value in observation.items()
        })
        success = bool(values["success"][0].item())
        red_ok = float(values["red_ok"][0].item())
        blue_ok = float(values["blue_ok"][0].item())
        side_ok = float(values["side_ok"][0].item())
        metrics = {
            "red_distance_m": float(values["red_distance_m"][0].item()),
            "blue_distance_m": float(values["blue_distance_m"][0].item()),
            "red_target_distance_m": float(values["red_target_distance_m"][0].item()),
            "blue_target_distance_m": float(values["blue_target_distance_m"][0].item()),
            "red_error_m": float(values["red_error_m"][0].item()),
            "blue_error_m": float(values["blue_error_m"][0].item()),
            "target_error_m": float(values["target_error_m"][0].item()),
            "on_requested_side": side_ok,
        }
        return EvaluationResult(
            success=success,
            progress=(red_ok + blue_ok + side_ok) / 3.0,
            metrics=metrics,
            failure_reason=None if success else (
                "The bottle must satisfy both distance "
                "constraints on the requested side of the anchor line"
            ),
        )


class TwoAnchorPlacementTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        orientations_env_xyzw = observation["orientations"]
        norms = orientations_env_xyzw.norm(dim=-1)
        unit = orientations_env_xyzw / norms.unsqueeze(-1).clamp_min(1e-8)
        up_dot = 1 - 2 * (unit[:, 0].square() + unit[:, 1].square())
        upright = (norms > 1e-8) & orientations_env_xyzw.isfinite().all(-1) & (up_dot >= math.cos(math.radians(5)))
        values = self.goal._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        return {self.goal.object_name: {
            "upright": bool(upright[0]),
            "on_requested_side": bool(values["side_ok"][0]),
        }}

    config: TwoAnchorPlacementTaskConfig
    objects: RigidObjects
    goal: TwoAnchorGoal

    def __init__(
        self, config: TwoAnchorPlacementTaskConfig, objects: RigidObjects,
    ) -> None:
        assets = tuple(objects.assets.values())
        if len(assets) != 1 or assets[0].kinematic:
            raise ValueError("two-anchor placement requires exactly one dynamic object")
        bottle = assets[0]
        goal_type = TwoAnchorGoal
        if config.evaluation.mode == EvaluationMode.QA:
            from .qa import TwoAnchorQAGoal
            goal_type = TwoAnchorQAGoal
        super().__init__(
            task_id=config.task,
            config=config,
            objects=objects,
            goal=goal_type(
                object_name=bottle.name,
                side_sign=SIDE_SIGNS[config.side],
                config=config,
            ),
        )

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self._validate_context_geometry(context)
        rng = random.Random(seed)
        object_name = self.goal.object_name
        size_m = self.metadata[object_name].size
        radius_m = math.hypot(*size_m[:2]) / 2.0
        gap_m = self.config.layout.minimum_object_gap_m
        for _ in range(self.config.layout.layout_sampling_attempts):
            red_x_env_m = rng.uniform(*self.config.red_anchor_x_range_env_m)
            red_y_env_m = rng.uniform(*self.config.red_anchor_y_range_env_m)
            blue_x_env_m = rng.uniform(*self.config.blue_anchor_x_range_env_m)
            blue_y_env_m = rng.uniform(*self.config.blue_anchor_y_range_env_m)
            red_distance_m = AnswerUnit.LENGTH.quantize(rng.uniform(*self.config.red_distance_range_m))
            blue_distance_m = AnswerUnit.LENGTH.quantize(rng.uniform(*self.config.blue_distance_range_m))
            try:
                target_x_env_m, target_y_env_m = _two_anchor_target(
                    (red_x_env_m, red_y_env_m),
                    (blue_x_env_m, blue_y_env_m),
                    red_distance_m,
                    blue_distance_m,
                    self.goal.side_sign,
                )
            except ValueError:
                continue
            if not self._target_fits_context(
                context, target_x_env_m, target_y_env_m, radius_m,
            ):
                continue
            for _ in range(self.config.layout.sampling_attempts_per_object):
                x_env_m = rng.uniform(*self.config.source_x_range_env_m)
                y_env_m = rng.uniform(*self.config.source_y_range_env_m)
                if any(
                    math.hypot(x_env_m - fixed_x_m, y_env_m - fixed_y_m)
                    < radius_m + gap_m
                    for fixed_x_m, fixed_y_m in (
                        (red_x_env_m, red_y_env_m),
                        (blue_x_env_m, blue_y_env_m),
                        (target_x_env_m, target_y_env_m),
                    )
                ):
                    continue
                layout = TaskLayout(
                    task_id=self.task_id,
                    seed=seed,
                    assets={object_name: AssetPlacement(
                        position_m=(
                            x_env_m,
                            y_env_m,
                            context.table_top_z_m
                            + size_m[2] / 2.0
                            + self.config.layout.spawn_clearance_m,
                        ),
                        orientation_xyzw=quaternion_xyzw_from_rpy(
                            0.0, 0.0, rng.uniform(-math.pi, math.pi),
                        ),
                    )},
                    parameters={
                        "red_anchor_x_env_m": red_x_env_m,
                        "red_anchor_y_env_m": red_y_env_m,
                        "blue_anchor_x_env_m": blue_x_env_m,
                        "blue_anchor_y_env_m": blue_y_env_m,
                        "red_distance_m": red_distance_m,
                        "blue_distance_m": blue_distance_m,
                        "target_x_env_m": target_x_env_m,
                        "target_y_env_m": target_y_env_m,
                    },
                )
                try:
                    self.validate_layout(context, layout)
                except ValueError:
                    continue
                return layout
        raise RuntimeError(f"Could not sample a two-anchor layout for seed {seed}")

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state:
            raise ValueError("two-anchor layouts have no joint state")
        if set(layout.parameters) != set(_LAYOUT_PARAMETER_NAMES):
            raise ValueError(
                "two-anchor layouts require anchor, distance, and target parameters"
            )

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        super().validate_layout(context, layout)
        self._validate_context_geometry(context)
        parameters = layout.parameters
        red_position_env_xy_m = (
            parameters["red_anchor_x_env_m"],
            parameters["red_anchor_y_env_m"],
        )
        blue_position_env_xy_m = (
            parameters["blue_anchor_x_env_m"],
            parameters["blue_anchor_y_env_m"],
        )
        red_distance_m = parameters["red_distance_m"]
        blue_distance_m = parameters["blue_distance_m"]
        if not (
            self.config.red_distance_range_m[0]
            <= red_distance_m
            <= self.config.red_distance_range_m[1]
            and self.config.blue_distance_range_m[0]
            <= blue_distance_m
            <= self.config.blue_distance_range_m[1]
        ):
            raise ValueError("sampled distances must lie in their configured ranges")
        target_x_env_m, target_y_env_m = _two_anchor_target(
            red_position_env_xy_m,
            blue_position_env_xy_m,
            red_distance_m,
            blue_distance_m,
            self.goal.side_sign,
        )
        if not (
            math.isclose(parameters["target_x_env_m"], target_x_env_m, abs_tol=1e-9)
            and math.isclose(parameters["target_y_env_m"], target_y_env_m, abs_tol=1e-9)
        ):
            raise ValueError("stored target position does not match the sampled geometry")
        for name, position_env_xy_m in (
            ("red anchor", red_position_env_xy_m),
            ("blue anchor", blue_position_env_xy_m),
        ):
            if not (
                context.x_range_m[0] <= position_env_xy_m[0] <= context.x_range_m[1]
                and context.y_range_m[0] <= position_env_xy_m[1] <= context.y_range_m[1]
            ):
                raise ValueError(f"{name} must lie in the robot placement area")

        object_name = self.goal.object_name
        placement = layout.assets[object_name]
        size_m = self.metadata[object_name].size
        radius_m = math.hypot(*size_m[:2]) / 2.0
        gap_m = self.config.layout.minimum_object_gap_m
        if not self._target_fits_context(
            context, target_x_env_m, target_y_env_m, radius_m,
        ):
            raise ValueError(
                "target point must fit the bottle inside the robot placement area"
            )
        x_env_m, y_env_m = placement.position_m[:2]
        if not (
            self.config.source_x_range_env_m[0] <= x_env_m <= self.config.source_x_range_env_m[1]
            and self.config.source_y_range_env_m[0] <= y_env_m <= self.config.source_y_range_env_m[1]
        ):
            raise ValueError("bottle must start in the source region")
        for fixed_x_m, fixed_y_m in (
            red_position_env_xy_m,
            blue_position_env_xy_m,
            (target_x_env_m, target_y_env_m),
        ):
            if math.hypot(x_env_m - fixed_x_m, y_env_m - fixed_y_m) < radius_m + gap_m:
                raise ValueError("bottle must start clear of the anchors and target")

    @staticmethod
    def _target_fits_context(
        context: PlacementContext,
        x_env_m: float,
        y_env_m: float,
        radius_m: float,
    ) -> bool:
        return (
            context.x_range_m[0] + radius_m <= x_env_m <= context.x_range_m[1] - radius_m
            and context.y_range_m[0] + radius_m <= y_env_m <= context.y_range_m[1] - radius_m
        )

    def _validate_context_geometry(self, context: PlacementContext) -> None:
        size_m = self.metadata[self.goal.object_name].size
        radius_m = math.hypot(*size_m[:2]) / 2.0
        for name, x_range_env_m, y_range_env_m in (
            (
                "red anchor",
                self.config.red_anchor_x_range_env_m,
                self.config.red_anchor_y_range_env_m,
            ),
            (
                "blue anchor",
                self.config.blue_anchor_x_range_env_m,
                self.config.blue_anchor_y_range_env_m,
            ),
        ):
            if not (
                context.x_range_m[0] <= x_range_env_m[0] <= x_range_env_m[1] <= context.x_range_m[1]
                and context.y_range_m[0] <= y_range_env_m[0] <= y_range_env_m[1] <= context.y_range_m[1]
            ):
                raise ValueError(f"{name} range must lie in the robot placement area")
        if not (
            context.x_range_m[0] + radius_m
            <= self.config.source_x_range_env_m[0]
            <= self.config.source_x_range_env_m[1]
            <= context.x_range_m[1] - radius_m
            and context.y_range_m[0] + radius_m
            <= self.config.source_y_range_env_m[0]
            <= self.config.source_y_range_env_m[1]
            <= context.y_range_m[1] - radius_m
        ):
            raise ValueError(
                "source region must fit the bottle inside the robot placement area"
            )

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        parameters = {
            'red_distance_cm': AnswerUnit.LENGTH.format(layout.parameters['red_distance_m']),
            'blue_distance_cm': AnswerUnit.LENGTH.format(layout.parameters['blue_distance_m']),
            'side': self.config.side,
            'distance_tolerance_cm': AnswerUnit.LENGTH.format(self.config.distance_tolerance_m),
        }
        if self.config.qa is not None:
            parameters['qa_tolerance_cm'] = AnswerUnit.LENGTH.format(self.config.qa.reference_tolerance_m)
        return self.instruction.format(**parameters)

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        red_x_env_m = layout.parameters["red_anchor_x_env_m"]
        red_y_env_m = layout.parameters["red_anchor_y_env_m"]
        blue_x_env_m = layout.parameters["blue_anchor_x_env_m"]
        blue_y_env_m = layout.parameters["blue_anchor_y_env_m"]
        line_length_m = math.hypot(
            blue_x_env_m - red_x_env_m, blue_y_env_m - red_y_env_m,
        )
        line_yaw_env_rad = math.atan2(
            blue_y_env_m - red_y_env_m, blue_x_env_m - red_x_env_m,
        )
        markers = self.config.markers
        line_z_env_m = context.table_top_z_m + markers.line_z_offset_m
        marker_z_env_m = context.table_top_z_m + markers.marker_z_offset_m
        identity = (0.0, 0.0, 0.0, 1.0)
        cuboids = (
            VisualCuboid(
                (
                    (red_x_env_m + blue_x_env_m) / 2.0,
                    (red_y_env_m + blue_y_env_m) / 2.0,
                    line_z_env_m,
                ),
                (line_length_m, markers.line_width_m, markers.thickness_m),
                quaternion_xyzw_from_rpy(0.0, 0.0, line_yaw_env_rad),
                markers.line_color,
            ),
            VisualCuboid(
                (red_x_env_m, red_y_env_m, marker_z_env_m),
                (markers.marker_size_m, markers.marker_size_m, markers.thickness_m), identity, markers.red_color,
            ),
            VisualCuboid(
                (blue_x_env_m, blue_y_env_m, marker_z_env_m),
                (markers.marker_size_m, markers.marker_size_m, markers.thickness_m), identity, markers.blue_color,
            ),
        )
        return TaskVisuals(
            cuboids=cuboids,
            assistance_cuboids=(self._distance_rulers(context, layout)
                               if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED else ()),
        )

    def _distance_rulers(
        self, context: PlacementContext, layout: TaskLayout,
    ) -> tuple[VisualCuboid, ...]:
        ruler = self.config.ruler
        identity = (0.0, 0.0, 0.0, 1.0)
        digits = (
            "abcdef", "bc", "abdeg", "abcdg", "bcfg",
            "acdfg", "acdefg", "abc", "abcdefg", "abcdfg",
        )
        segments = {
            "a": (0.0, 1.0, 1.0, 0.0),
            "b": (0.5, 0.5, 0.0, 1.0),
            "c": (0.5, -0.5, 0.0, 1.0),
            "d": (0.0, -1.0, 1.0, 0.0),
            "e": (-0.5, -0.5, 0.0, 1.0),
            "f": (-0.5, 0.5, 0.0, 1.0),
            "g": (0.0, 0.0, 1.0, 0.0),
        }
        max_cm = math.ceil(100 * max(
            self.config.red_distance_range_m[1], self.config.blue_distance_range_m[1],
        ))
        cuboids: list[VisualCuboid] = []
        for anchor_index, (anchor, color, minor_color) in enumerate((
            ("red", ruler.red_color, ruler.red_minor_color),
            ("blue", ruler.blue_color, ruler.blue_minor_color),
        )):
            x_env_m = layout.parameters[f"{anchor}_anchor_x_env_m"]
            y_env_m = layout.parameters[f"{anchor}_anchor_y_env_m"]
            z_env_m = context.table_top_z_m + ruler.ring_z_offsets_m[anchor_index]
            for radius_cm in range(1, max_cm + 1):
                radius_m = radius_cm / 100.0
                major = radius_cm % ruler.label_interval_cm == 0
                width_m = ruler.major_width_m if major else ruler.minor_width_m
                for index in range(ruler.segments):
                    angle_rad = math.tau * (index + 0.5) / ruler.segments
                    apothem_m = radius_m * math.cos(math.pi / ruler.segments)
                    cuboids.append(VisualCuboid(
                        (x_env_m + apothem_m * math.cos(angle_rad),
                         y_env_m + apothem_m * math.sin(angle_rad), z_env_m),
                        (2 * radius_m * math.sin(math.pi / ruler.segments) + width_m,
                         width_m, ruler.thickness_m),
                        quaternion_xyzw_from_rpy(0.0, 0.0, angle_rad + math.pi / 2),
                        color if major else minor_color,
                    ))
                if not major:
                    continue
                label = str(radius_cm)
                label_y_env_m = y_env_m + radius_m
                cuboids.append(VisualCuboid(
                    (x_env_m, label_y_env_m, context.table_top_z_m + ruler.label_z_offset_m),
                    (len(label) * ruler.label_spacing_m + ruler.label_padding_m,
                     ruler.label_height_m + 2 * ruler.label_padding_m, ruler.thickness_m),
                    identity, ruler.label_background_color,
                ))
                for digit_index, digit in enumerate(label):
                    digit_x_env_m = x_env_m + (digit_index - (len(label) - 1) / 2) * ruler.label_spacing_m
                    for segment in digits[int(digit)]:
                        dx, dy, horizontal, vertical = segments[segment]
                        cuboids.append(VisualCuboid(
                            (digit_x_env_m + dx * ruler.label_height_m / 2,
                             label_y_env_m + dy * ruler.label_height_m / 2,
                             context.table_top_z_m + ruler.label_z_offset_m + ruler.label_gap_m),
                            (horizontal * ruler.label_height_m / 2 + ruler.label_stroke_width_m,
                             vertical * ruler.label_height_m / 2 + ruler.label_stroke_width_m,
                             ruler.thickness_m),
                            identity, ruler.label_color,
                        ))
        return tuple(cuboids)
