"""Place four object centers at the vertices of an anchored tabletop rectangle."""

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import permutations
from typing import Literal, Self

import torch
from pydantic import model_validator
from torch import Tensor

from robometricx.config.base import Position2, PositiveFloat, PositiveInt
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectOrientations,
    ObjectPositions, ObservationSource,
)
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.placement import PlacementContext, generate_tabletop_layout
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid
from .visuals import scale_label

VERTEX_OFFSETS = ((0, 0), (1, 0), (0, 1), (1, 1))


class RectangleFormationTaskConfig(TaskConfig):
    task: Literal["rectangle_formation"] = "rectangle_formation"
    width_range_cm: tuple[PositiveInt, PositiveInt]
    height_range_cm: tuple[PositiveInt, PositiveInt]
    target_x_range_env_m: Position2
    target_y_range_env_m: Position2
    source_x_range_env_m: Position2
    source_y_range_env_m: Position2
    position_tolerance_m: PositiveFloat
    qa_position_tolerance_m: PositiveFloat = 0.001

    @property
    def axes(self) -> tuple[tuple[str, str, tuple[int, int], tuple[float, float]], ...]:
        """Size parameter, anchor parameter, size range and vertex region of each rectangle axis."""
        return (
            ("width_m", "anchor_x_env_m", self.width_range_cm, self.target_x_range_env_m),
            ("height_m", "anchor_y_env_m", self.height_range_cm, self.target_y_range_env_m),
        )

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        for name in ("width_range_cm", "height_range_cm", "target_x_range_env_m", "target_y_range_env_m",
                     "source_x_range_env_m", "source_y_range_env_m"):
            lower, upper = getattr(self, name)
            if lower > upper:
                raise ValueError(f"{name} must be ordered")
        for size, _, size_range_cm, target_range_env_m in self.axes:
            if size_range_cm[1] / 100 > target_range_env_m[1] - target_range_env_m[0]:
                raise ValueError(f"the vertex region must contain the largest {size}")
        if 2 * self.position_tolerance_m >= min(self.width_range_cm[0], self.height_range_cm[0]) / 100:
            raise ValueError("position tolerance must not overlap neighboring vertices")
        return self


def rectangle_vertices_env_m(parameters: Tensor) -> Tensor:
    offsets = parameters.new_tensor(VERTEX_OFFSETS)
    return parameters[..., None, :2] + offsets * parameters[..., None, 2:]


@dataclass(frozen=True, slots=True)
class RectangleFormationGoal:
    object_names: tuple[str, ...]
    object_size_m: tuple[float, float, float]
    config: RectangleFormationTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions": ObjectPositions(self.object_names),
            "orientations": ObjectOrientations(self.object_names),
            "parameters": LayoutParameters(("anchor_x_env_m", "anchor_y_env_m", "width_m", "height_m")),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        object_positions_env_m = observation["positions"]
        batch = object_positions_env_m.shape[0]
        shapes = {"positions": (batch, 4, 3), "orientations": (batch, 4, 4),
                  "parameters": (batch, 4)}
        if any(observation[name].shape != shape for name, shape in shapes.items()):
            raise ValueError("invalid rectangle-formation evaluator observation shapes")
        target_positions_env_m = rectangle_vertices_env_m(observation["parameters"])
        assignments = torch.tensor(tuple(permutations(range(4))), device=object_positions_env_m.device)
        distances_m = torch.linalg.vector_norm(
            object_positions_env_m[:, :, None, :2] - target_positions_env_m[:, None, :, :], dim=-1,
        )
        candidate_errors_m = distances_m[:, torch.arange(4, device=assignments.device), assignments]
        best = candidate_errors_m.sum(dim=-1).argmin(dim=1)
        matched_vertices = assignments[best]
        position_errors_m = distances_m.gather(2, matched_vertices.unsqueeze(-1)).squeeze(-1)

        object_orientations_env_xyzw = observation["orientations"]
        norms = object_orientations_env_xyzw.norm(dim=-1)
        config = self.config
        placed = ((position_errors_m <= config.position_tolerance_m) & (norms > 1e-8))
        finite = torch.stack([value.flatten(1).isfinite().all(1) for value in observation.values()]).all(0)
        placed &= finite.unsqueeze(-1)
        return {
            "position_errors_m": position_errors_m, "placed": placed, "success": placed.all(1),
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not value.isfinite().all() for value in observation.values()):
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason="Non-finite observation")
        values = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        success = bool(values["success"][0].item())
        placed_count = int(values["placed"][0].sum().item())
        metrics = {f"{name}_position_error_m": value for name, value in
                   zip(self.object_names, values["position_errors_m"][0].tolist(), strict=True)}
        return EvaluationResult(
            success=success, progress=placed_count / 4, metrics=metrics,
            failure_reason=None if success else "Four distinct vertices must have objects within position tolerance",
        )


@dataclass(frozen=True, slots=True)
class RectangleAnchorGoal:
    object_names: tuple[str, ...]
    object_size_m: tuple[float, float, float]
    position_tolerance_m: float

    def answer_fields(self) -> tuple[str, ...]:
        return ('anchor_x_env_m', 'anchor_y_env_m')

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            field: AnswerField(
                f'Red cross intersection, the minimum-X/minimum-Y rectangle vertex: environment-frame {axis} coordinate.',
                AnswerUnit.LENGTH,
            ) for field, axis in zip(self.answer_fields(), ('X', 'Y'), strict=True)
        }

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {'positions': ObjectPositions(self.object_names)}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        positions_env_m = observation['positions']
        return torch.zeros(positions_env_m.shape[0], dtype=torch.bool, device=positions_env_m.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0, metrics={'report_coverage': 0.0},
                                failure_reason='No rectangle anchor coordinates submitted')

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()):
            raise ValueError('Submit exactly anchor_x_env_m and anchor_y_env_m')
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in answers.values()):
            raise ValueError('Anchor coordinates must be finite numbers in meters')
        parameters = layout.parameters
        position_error_m = math.hypot(answers['anchor_x_env_m'] - parameters['anchor_x_env_m'],
                                     answers['anchor_y_env_m'] - parameters['anchor_y_env_m'])
        success = position_error_m <= self.position_tolerance_m + 1e-12
        return EvaluationResult(
            success=success, progress=float(success), metrics={
                'report_coverage': 1.0,
                'estimated_anchor_x_env_m': answers['anchor_x_env_m'],
                'estimated_anchor_y_env_m': answers['anchor_y_env_m'],
                'true_anchor_x_env_m': parameters['anchor_x_env_m'],
                'true_anchor_y_env_m': parameters['anchor_y_env_m'],
                'position_error_m': position_error_m, 'position_tolerance_m': self.position_tolerance_m,
            }, failure_reason=None if success else 'Rectangle anchor error exceeds the configured tolerance',
        )


class RectangleFormationTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        orientations_env_xyzw = observation["orientations"]
        norms = orientations_env_xyzw.norm(dim=-1)
        unit = orientations_env_xyzw / norms.unsqueeze(-1).clamp_min(1e-8)
        up_dot = 1 - 2 * (unit[:, 0].square() + unit[:, 1].square())
        upright = (norms > 1e-8) & orientations_env_xyzw.isfinite().all(-1) & (up_dot >= math.cos(math.radians(5)))
        return {name: {"upright": bool(passed)} for name, passed
                in zip(self.goal.object_names, upright, strict=True)}

    config: RectangleFormationTaskConfig
    objects: RigidObjects
    goal: RectangleFormationGoal | RectangleAnchorGoal

    def __init__(self, config: RectangleFormationTaskConfig, objects: RigidObjects) -> None:
        assets = tuple(objects.assets.values())
        if len(assets) != 4:
            raise ValueError("rectangle formation requires exactly four objects")
        first = assets[0]
        if any(asset.kinematic or asset.usd_path != first.usd_path or asset.scale != first.scale
               or asset.metadata_path != first.metadata_path for asset in assets):
            raise ValueError("rectangle formation requires identical dynamic objects with centered origins")
        size_m = objects.metadata[first.name].size
        if (math.hypot(*size_m[:2]) + config.layout.minimum_object_gap_m
                > min(config.width_range_cm[0], config.height_range_cm[0]) / 100):
            raise ValueError("objects do not fit the rectangle with the configured clearance")
        if config.evaluation.mode == EvaluationMode.QA:
            goal = RectangleAnchorGoal(tuple(objects.assets), size_m, config.qa_position_tolerance_m)
        else:
            goal = RectangleFormationGoal(tuple(objects.assets), size_m, config)
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        sizes_m = {size: rng.randint(*size_range_cm) / 100 for size, _, size_range_cm, _ in self.config.axes}
        source_context = context.model_copy(update={
            "x_range_m": self.config.source_x_range_env_m,
            "y_range_m": self.config.source_y_range_env_m,
        })
        for _ in range(self.config.layout.layout_sampling_attempts):
            anchors_env_m = {anchor: rng.uniform(lower_env_m, upper_env_m - sizes_m[size])
                             for size, anchor, _, (lower_env_m, upper_env_m) in self.config.axes}
            layout = generate_tabletop_layout(
                task_id=self.task_id, context=source_context, asset_sizes_m=self.objects.sizes_m,
                fixed_asset_placements={}, seed=rng.randrange(2**32), **self.config.layout.model_dump(),
            ).model_copy(update={"seed": seed, "parameters": {**anchors_env_m, **sizes_m}})
            try:
                self.validate_layout(context, layout)
            except ValueError:
                continue
            return layout
        raise RuntimeError(f"Could not sample a rectangle layout for seed {seed}")

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state or set(layout.parameters) != {"anchor_x_env_m", "anchor_y_env_m", "width_m", "height_m"}:
            raise ValueError("rectangle layouts require anchor, width and height parameters")
        for size, anchor, (lower_cm, upper_cm), (lower_env_m, upper_env_m) in self.config.axes:
            size_m = layout.parameters[size]
            size_cm = round(size_m * 100, 10)
            if not lower_cm <= size_cm <= upper_cm or not size_cm.is_integer():
                raise ValueError(f"{size} is outside its configured range")
            if not lower_env_m <= layout.parameters[anchor] <= upper_env_m - size_m + 1e-9:
                raise ValueError(f"{anchor} places the rectangle outside its vertex region")

    def _vertices(self, layout: TaskLayout) -> tuple[tuple[float, float], ...]:
        p = layout.parameters
        return tuple((p["anchor_x_env_m"] + dx * p["width_m"], p["anchor_y_env_m"] + dy * p["height_m"])
                     for dx, dy in VERTEX_OFFSETS)

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        super().validate_layout(context, layout)
        super().validate_layout(context.model_copy(update={
            "x_range_m": self.config.source_x_range_env_m,
            "y_range_m": self.config.source_y_range_env_m,
        }), layout)
        radius_m = math.hypot(*self.goal.object_size_m[:2]) / 2
        for x_env_m, y_env_m in self._vertices(layout):
            if not (context.x_range_m[0] + radius_m <= x_env_m <= context.x_range_m[1] - radius_m
                    and context.y_range_m[0] + radius_m <= y_env_m <= context.y_range_m[1] - radius_m):
                raise ValueError("rectangle targets must fit in the placement area")
            if any(math.hypot(x_env_m - p.position_m[0], y_env_m - p.position_m[1])
                   < max(2 * radius_m + self.config.layout.minimum_object_gap_m,
                         2 * self.config.position_tolerance_m) for p in layout.assets.values()):
                raise ValueError("initial objects must leave every target clear")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(width_cm=AnswerUnit.LENGTH.format(layout.parameters["width_m"]),
                                       height_cm=AnswerUnit.LENGTH.format(layout.parameters["height_m"]),
                                       position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.position_tolerance_m),
                                       qa_position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa_position_tolerance_m))

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        x_env_m, y_env_m = self._vertices(layout)[0]
        reach_m = math.hypot(*self.goal.object_size_m[:2]) / 2 + 0.018
        marker_z_env_m = context.table_top_z_m + (
            0.0014 if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED else 0.0005
        )
        cuboids = []
        labels = []
        for size_m in ((2 * reach_m, 0.004, 0.001), (0.004, 2 * reach_m, 0.001)):
            cuboids.append(VisualCuboid(
                (x_env_m, y_env_m, marker_z_env_m),
                size_m, (0.0, 0.0, 0.0, 1.0), (0.95, 0.04, 0.04),
            ))
        if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED:
            p = layout.parameters
            for axis, extent_m, color in (
                (0, p["width_m"], (0.02, 0.02, 0.02)),
                (1, p["height_m"], (0.02, 0.02, 0.02)),
            ):
                length_cm = (math.ceil(extent_m*10)+1)*10
                angle_rad = axis*math.pi/2
                orientation_env_xyzw = (0.0, 0.0, math.sin(angle_rad/2), math.cos(angle_rad/2))
                center_env_m = [x_env_m, y_env_m, context.table_top_z_m+0.0004]
                center_env_m[axis] += (length_cm/100+0.04)/2
                center_env_m[1-axis] -= 0.020
                cuboids.append(VisualCuboid(
                    tuple(center_env_m), (length_cm/100+0.16, 0.090, 0.0004),
                    orientation_env_xyzw, (0.94, 0.94, 0.94),
                ))
                center_env_m = [x_env_m, y_env_m, context.table_top_z_m+0.0010]
                center_env_m[axis] += (length_cm/100-0.05)/2
                cuboids.append(VisualCuboid(
                    tuple(center_env_m), (length_cm/100+0.05, 0.003, 0.0004),
                    orientation_env_xyzw, color,
                ))
                for index in range(-5, length_cm+1):
                    if index % 5 == 0:
                        label_position_env_m = [x_env_m, y_env_m, context.table_top_z_m+0.0015]
                        label_position_env_m[axis] += index/100
                        label_position_env_m[1-axis] -= 0.040
                        labels.append(scale_label(str(index), tuple(label_position_env_m), height_m=0.018))
                    if index == 0:
                        continue
                    center_env_m = [x_env_m, y_env_m, context.table_top_z_m+0.0010]
                    center_env_m[axis] += index/100
                    cuboids.append(VisualCuboid(
                        tuple(center_env_m), (0.003 if index % 5 == 0 else 0.002,
                                              0.030 if index % 5 == 0 else 0.016, 0.0004),
                        orientation_env_xyzw, color,
                    ))
                for sign in (-1, 1):
                    center_env_m = [x_env_m, y_env_m, context.table_top_z_m+0.0010]
                    center_env_m[axis] += length_cm/100-0.006
                    center_env_m[1-axis] += sign*0.006
                    arrow_angle_rad = angle_rad + (2*axis-1)*sign*math.pi/4
                    cuboids.append(VisualCuboid(
                        tuple(center_env_m), (0.017, 0.002, 0.0004),
                        (0.0, 0.0, math.sin(arrow_angle_rad/2), math.cos(arrow_angle_rad/2)), color,
                    ))
                label_position_env_m = [x_env_m, y_env_m, context.table_top_z_m+0.0015]
                label_position_env_m[axis] += length_cm/100+0.055
                labels.append(scale_label('+X cm' if axis == 0 else '+Y cm',
                                          tuple(label_position_env_m), height_m=0.014))
        return TaskVisuals(cuboids=tuple(cuboids), meshes=tuple(labels))
