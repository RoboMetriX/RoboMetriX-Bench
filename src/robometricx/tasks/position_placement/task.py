"""Place an object at a polar offset from a tabletop reference."""

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import torch
from pydantic import Field, model_validator
from torch import Tensor

from robometricx.config.base import FiniteFloat, Position2, PositiveFloat
from robometricx.skills.geometry import quaternion_xyzw_from_rpy
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectPositions, ObjectOrientations, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationTermCfg


def _qa_positions(env: 'ManagerBasedEnv', object_name: str) -> Tensor:
    if env.num_envs != 1 or torch.count_nonzero(env.scene.env_origins).item():
        raise ValueError('World-coordinate QA requires one environment at the world origin')
    return env.scene[object_name].data.root_pos_w.torch.unsqueeze(1)


class PositionPlacementTaskConfig(TaskConfig):
    reference_x_range_env_m: Position2
    reference_y_range_env_m: Position2
    source_x_range_env_m: Position2
    source_y_range_env_m: Position2
    distance_values_m: tuple[PositiveFloat, ...] = Field(min_length=1)
    angle_values_deg: tuple[FiniteFloat, ...] = Field(min_length=1)
    position_tolerance_m: PositiveFloat
    angle_tolerance_deg: PositiveFloat
    qa_position_tolerance_m: PositiveFloat

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        for bounds in (
            self.reference_x_range_env_m, self.reference_y_range_env_m,
            self.source_x_range_env_m, self.source_y_range_env_m,
        ):
            if bounds[0] > bounds[1]:
                raise ValueError("placement ranges must be ordered")
        for values in (self.distance_values_m, self.angle_values_deg):
            if len(set(values)) != len(values):
                raise ValueError("distance and angle choices must be unique")
        if any(not 0 <= angle < 360 for angle in self.angle_values_deg):
            raise ValueError("angles must be in [0, 360) degrees")
        if self.position_tolerance_m >= min(self.distance_values_m):
            raise ValueError("position tolerance must be smaller than every target distance")
        return self


def _target_position_env_xy_m(parameters: dict[str, float]) -> tuple[float, float]:
    angle_rad = math.radians(parameters["angle_deg"])
    distance_m = parameters["distance_m"]
    return (
        parameters["reference_x_env_m"] + distance_m * math.cos(angle_rad),
        parameters["reference_y_env_m"] + distance_m * math.sin(angle_rad),
    )


@dataclass(frozen=True, slots=True)
class PositionPlacementGoal:
    object_name: str
    object_size_m: tuple[float, float, float]
    config: PositionPlacementTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions": ObjectPositions((self.object_name,)),
            "orientations": ObjectOrientations((self.object_name,)),
            "parameters": LayoutParameters((
                "reference_x_env_m", "reference_y_env_m", "distance_m", "angle_deg",
            )),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        position_env_m = observation["positions"][:, 0]
        parameters = observation["parameters"]
        angle_rad = torch.deg2rad(parameters[:, 3])
        target_env_xy_m = parameters[:, :2] + parameters[:, 2:3] * torch.stack(
            (angle_rad.cos(), angle_rad.sin()), dim=-1,
        )
        position_error_m = torch.linalg.vector_norm(position_env_m[:, :2] - target_env_xy_m, dim=-1)
        offset_env_xy_m = position_env_m[:, :2] - parameters[:, :2]
        radius_m = torch.linalg.vector_norm(offset_env_xy_m, dim=-1)
        radius_error_m = (radius_m - parameters[:, 2]).abs()
        angle_delta_rad = torch.atan2(offset_env_xy_m[:, 1], offset_env_xy_m[:, 0]) - angle_rad
        angle_error_deg = torch.rad2deg(torch.atan2(angle_delta_rad.sin(), angle_delta_rad.cos()).abs())
        finite = torch.stack(tuple(torch.isfinite(observation[name]).flatten(1).all(1) for name in ("positions", "parameters"))).all(0)
        success = (
            finite
            & (radius_m > 1e-8)
            & (radius_error_m <= self.config.position_tolerance_m)
            & (angle_error_deg <= self.config.angle_tolerance_deg)
        )
        return {
            "position_error_m": position_error_m,
            "radius_error_m": radius_error_m,
            "angle_error_deg": angle_error_deg,
            "success": success,
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not torch.isfinite(observation[name]).all() for name in ("positions", "parameters")):
            return EvaluationResult(success=False, progress=0.0, failure_reason="Non-finite observation")
        if torch.linalg.vector_norm(observation['positions'][0, :2] - observation['parameters'][:2]).item() <= 1e-8:
            return EvaluationResult(success=False, progress=0.0, failure_reason='Undefined azimuth at origin')
        values = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        success = bool(values["success"][0].item())
        metrics = {name: float(value[0].item()) for name, value in values.items() if name != "success"}
        return EvaluationResult(
            success=success, progress=float(success), metrics=metrics,
            failure_reason=None if success else "Radial and angular errors must meet their tolerances",
        )


@dataclass(frozen=True, slots=True)
class ReferencePositionGoal:
    object_name: str
    object_size_m: tuple[float, float, float]
    config: PositionPlacementTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {'positions': ObjectPositions((self.object_name,))}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return torch.zeros(observation['positions'].shape[0], device=observation['positions'].device, dtype=torch.bool)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0, failure_reason='No origin coordinates submitted')

    def answer_fields(self) -> tuple[str, ...]:
        return ('origin_x_env_m', 'origin_y_env_m')

    def answer_schema(self) -> dict[str, AnswerField]:
        return {field: AnswerField(f'Red origin center {axis} coordinate in the environment frame.', AnswerUnit.LENGTH)
                for field, axis in zip(self.answer_fields(), ('X', 'Y'), strict=True)}

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()) or any(not math.isfinite(value) for value in answers.values()):
            return EvaluationResult(success=False, progress=0.0, failure_reason='Submit both finite origin coordinates')
        error_m = math.hypot(answers['origin_x_env_m'] - layout.parameters['reference_x_env_m'],
                             answers['origin_y_env_m'] - layout.parameters['reference_y_env_m'])
        if not math.isfinite(error_m):
            return EvaluationResult(success=False, progress=0.0, failure_reason='Origin error is not finite')
        success = error_m <= self.config.qa_position_tolerance_m
        return EvaluationResult(success=success, progress=float(success),
            metrics={'origin_position_error_m': error_m},
            failure_reason=None if success else 'Origin position error exceeds tolerance')


class PositionPlacementTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        orientations_env_xyzw = observation["orientations"]
        norms = orientations_env_xyzw.norm(dim=-1)
        unit = orientations_env_xyzw / norms.unsqueeze(-1).clamp_min(1e-8)
        up_dot = 1 - 2 * (unit[:, 0].square() + unit[:, 1].square())
        upright = (norms > 1e-8) & orientations_env_xyzw.isfinite().all(-1) & (up_dot >= math.cos(math.radians(5)))
        return {name: {"upright": bool(passed)} for name, passed
                in zip((self.goal.object_name,), upright, strict=True)}

    config: PositionPlacementTaskConfig
    objects: RigidObjects
    goal: PositionPlacementGoal | ReferencePositionGoal

    def build_evaluator_terms(self, context: PlacementContext) -> dict[str, 'ObservationTermCfg']:
        if self.config.evaluation.mode != EvaluationMode.QA:
            return super().build_evaluator_terms(context)
        from isaaclab.managers import ObservationTermCfg
        return {'positions': ObservationTermCfg(func=_qa_positions, params={'object_name': self.goal.object_name})}

    def __init__(self, config: PositionPlacementTaskConfig, objects: RigidObjects) -> None:
        if len(objects.assets) != 1:
            raise ValueError("position placement requires one dynamic, origin-centered object")
        asset = next(iter(objects.assets.values()))
        size_m = objects.metadata[asset.name].size
        if asset.kinematic:
            raise ValueError("position placement requires a dynamic object")
        super().__init__(
            task_id=config.task,
            config=config, objects=objects,
            goal=(ReferencePositionGoal(asset.name, size_m, config) if config.evaluation.mode == EvaluationMode.QA
                  else PositionPlacementGoal(asset.name, size_m, config)),
        )

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        for _ in range(self.config.layout.layout_sampling_attempts):
            parameters = {
                "reference_x_env_m": rng.uniform(*self.config.reference_x_range_env_m),
                "reference_y_env_m": rng.uniform(*self.config.reference_y_range_env_m),
                "distance_m": rng.choice(self.config.distance_values_m),
                "angle_deg": rng.choice(self.config.angle_values_deg),
            }
            for _ in range(self.config.layout.sampling_attempts_per_object):
                placement = AssetPlacement(
                    position_m=(
                        rng.uniform(*self.config.source_x_range_env_m),
                        rng.uniform(*self.config.source_y_range_env_m),
                        context.table_top_z_m + self.goal.object_size_m[2] / 2 + self.config.layout.spawn_clearance_m,
                    ),
                    orientation_xyzw=quaternion_xyzw_from_rpy(0, 0, rng.uniform(-math.pi, math.pi)),
                )
                layout = TaskLayout(
                    task_id=self.task_id, seed=seed,
                    assets={self.goal.object_name: placement}, parameters=parameters,
                )
                try:
                    self.validate_layout(context, layout)
                except ValueError:
                    continue
                return layout
        raise RuntimeError(f"Could not sample a position-placement layout for seed {seed}")

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        p = layout.parameters
        if layout.joint_state or set(p) != {"reference_x_env_m", "reference_y_env_m", "distance_m", "angle_deg"}:
            raise ValueError("position-placement layouts require a reference, distance and angle")
        for name, bounds in (
            ("reference_x_env_m", self.config.reference_x_range_env_m),
            ("reference_y_env_m", self.config.reference_y_range_env_m),
        ):
            if not bounds[0] <= p[name] <= bounds[1]:
                raise ValueError(f"{name} is outside its configured range")
        if p["distance_m"] not in self.config.distance_values_m or p["angle_deg"] not in self.config.angle_values_deg:
            raise ValueError("target distance or angle is outside its configured choices")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        super().validate_layout(context, layout)
        p = layout.parameters
        target_env_xy_m = _target_position_env_xy_m(p)
        reference_env_xy_m = (p["reference_x_env_m"], p["reference_y_env_m"])
        radius_m = math.hypot(*self.goal.object_size_m[:2]) / 2
        for point in (reference_env_xy_m, target_env_xy_m):
            if not all(lower + radius_m <= value <= upper - radius_m for value, (lower, upper) in zip(
                point, (context.x_range_m, context.y_range_m), strict=True,
            )):
                raise ValueError("reference and target must fit in the placement area")
        position_env_xy_m = layout.assets[self.goal.object_name].position_m[:2]
        for value, bounds in zip(position_env_xy_m, (self.config.source_x_range_env_m, self.config.source_y_range_env_m), strict=True):
            if not bounds[0] <= value <= bounds[1]:
                raise ValueError("object is outside its source region")
        clearance_m = 2 * radius_m + self.config.layout.minimum_object_gap_m
        if any(math.dist(position_env_xy_m, point) <= max(clearance_m, self.config.position_tolerance_m) for point in (reference_env_xy_m, target_env_xy_m)):
            raise ValueError("initial object must leave the reference and target clear")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            distance_cm=AnswerUnit.LENGTH.format(layout.parameters["distance_m"]),
            angle_deg=AnswerUnit.ANGLE.format(layout.parameters["angle_deg"]),
            position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.position_tolerance_m),
            angle_tolerance_deg=AnswerUnit.ANGLE.format(self.config.angle_tolerance_deg),
            qa_position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa_position_tolerance_m),
        )

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        x = layout.parameters["reference_x_env_m"]
        y = layout.parameters["reference_y_env_m"]
        z = context.table_top_z_m + 0.0005
        identity = (0.0, 0.0, 0.0, 1.0)
        white = (0.95, 0.95, 0.95)
        cuboids = (
            VisualCuboid((x, y, z + 0.0001), (0.020, 0.020, 0.001), identity, (0.95, 0.04, 0.04)),
            VisualCuboid((x + 0.025, y, z), (0.05, 0.006, 0.001), identity, white),
            VisualCuboid((x + 0.046, y - 0.004, z), (0.018, 0.006, 0.001), quaternion_xyzw_from_rpy(0, 0, math.pi / 4), white),
            VisualCuboid((x + 0.046, y + 0.004, z), (0.018, 0.006, 0.001), quaternion_xyzw_from_rpy(0, 0, -math.pi / 4), white),
        )
        return TaskVisuals(cuboids=cuboids, assistance_cuboids=self._protractor((x, y, z)))

    def _protractor(self, center_env_m: tuple[float, float, float]) -> tuple[VisualCuboid, ...]:
        radius_m = max(self.config.distance_values_m)
        x_env_m, y_env_m, z_env_m = center_env_m
        cuboids: list[VisualCuboid] = []

        def line(start: tuple[float, float], end: tuple[float, float], width_m: float) -> None:
            dx, dy = end[0] - start[0], end[1] - start[1]
            cuboids.append(VisualCuboid(
                (x_env_m + (start[0] + end[0]) / 2, y_env_m + (start[1] + end[1]) / 2, z_env_m),
                (math.hypot(dx, dy), width_m, 0.0001),
                quaternion_xyzw_from_rpy(0, 0, math.atan2(dy, dx)), (0.02, 0.08, 0.20),
            ))

        def polar(radius: float, degrees: float) -> tuple[float, float]:
            angle = math.radians(degrees)
            return radius * math.cos(angle), radius * math.sin(angle)

        segments = (
            ((0, 1), (1, 1)), ((1, 1), (1, 0.5)), ((1, 0.5), (1, 0)),
            ((0, 0), (1, 0)), ((0, 0.5), (0, 0)), ((0, 1), (0, 0.5)),
            ((0, 0.5), (1, 0.5)),
        )
        digits = ("012345", "12", "01643", "01236", "5612", "05623", "054326", "012", "0123456", "012356")
        letters = {
            "c": (((1, 0.7), (0, 0.7)), ((0, 0.7), (0, 0)), ((0, 0), (1, 0))),
            "m": (((0, 0), (0, 0.7)), ((0, 0.7), (0.5, 0.4)), ((0.5, 0.4), (1, 0.7)), ((1, 0.7), (1, 0))),
            "°": (((0.2, 1), (0.8, 1)), ((0.8, 1), (0.8, 0.7)), ((0.8, 0.7), (0.2, 0.7)), ((0.2, 0.7), (0.2, 1))),
        }

        def label(text: str, center: tuple[float, float], height_m: float) -> None:
            width_m = height_m * 0.55
            advance_m = width_m * 1.4
            left = center[0] - (advance_m * (len(text) - 1) + width_m) / 2
            bottom = center[1] - height_m / 2
            for index, char in enumerate(text):
                strokes = tuple(segments[int(s)] for s in digits[int(char)]) if char.isdigit() else letters[char]
                for start, end in strokes:
                    line(
                        (left + index * advance_m + start[0] * width_m, bottom + start[1] * height_m),
                        (left + index * advance_m + end[0] * width_m, bottom + end[1] * height_m),
                        0.0016,
                    )

        background_radius_m = radius_m + 0.058
        cuboids.append(VisualCuboid(
            (x_env_m, y_env_m, z_env_m - 0.0002),
            (2 * background_radius_m, 2 * background_radius_m, 0.0001),
            (0.0, 0.0, 0.0, 1.0), (0.85, 0.88, 0.90),
        ))
        for cm in range(5, math.ceil(radius_m * 100) + 1, 5):
            radius = cm / 100
            for angle in range(0, 360, 2):
                line(polar(radius, angle), polar(radius, angle + 2), 0.0015)
            label(f"{cm}cm", (radius - 0.020, 0.015), 0.016)
        for angle in range(0, 360, 5):
            major = angle % 30 == 0
            line(polar(radius_m - (0.010 if major else 0.004), angle), polar(radius_m, angle), 0.0015)
            if major:
                line(polar(0.055, angle), polar(radius_m, angle), 0.0010)
                label(f"{angle}°", polar(radius_m + 0.030, angle), 0.020)
        return tuple(cuboids)
