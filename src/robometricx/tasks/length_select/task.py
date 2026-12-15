"""Select a screwdriver by its metric length and place it inside an open toolbox."""

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self

import torch
from pydantic import model_validator

from robometricx.config.base import FrozenModel, Name, Position2, Position3, PositiveFloat
from robometricx.skills.geometry import quaternion_xyzw_from_rpy, rotate_vector_xyzw
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectOrientations, ObjectPositions, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.selection_region import match_target
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid


class LengthSelectQAConfig(FrozenModel):
    absolute_error_tolerance_m: PositiveFloat


class LengthSelectTaskConfig(TaskConfig):
    qa: LengthSelectQAConfig
    toolbox_name: Name
    toolbox_position_env_xy_m: Position2
    interior_lower_toolbox_m: Position3
    interior_upper_toolbox_m: Position3
    measurement_axis: Literal['x', 'y']
    measurement_zero_env_xy_m: Position2
    measurement_lane_size_m: tuple[PositiveFloat, PositiveFloat]
    measurement_lane_spacing_m: PositiveFloat
    measurement_axis_length_m: PositiveFloat

    @property
    def measurement_axis_index(self) -> int:
        return ('x', 'y').index(self.measurement_axis)

    @model_validator(mode='after')
    def _validate_interior(self) -> Self:
        if any(a >= b for a, b in zip(self.interior_lower_toolbox_m, self.interior_upper_toolbox_m, strict=True)):
            raise ValueError('Toolbox interior bounds must be ordered lower to upper')
        if self.measurement_lane_spacing_m < self.measurement_lane_size_m[1]:
            raise ValueError('Measurement lanes must not overlap')
        divisions = self.measurement_axis_length_m / 0.05
        if not math.isclose(divisions, round(divisions), abs_tol=1e-9):
            raise ValueError('The measurement axis length must be a multiple of 5 cm')
        return self


def _rotate(orientation_xyzw: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    imaginary = orientation_xyzw[..., :3]
    cross = 2 * torch.linalg.cross(imaginary, vector)
    return vector + orientation_xyzw[..., 3:] * cross + torch.linalg.cross(imaginary, cross)


@dataclass(frozen=True, slots=True)
class ToolboxGoal:
    object_names: tuple[str, ...]
    object_vertices_m: tuple[tuple[tuple[float, float, float], ...], ...]
    object_lengths_m: tuple[float, ...]
    config: LengthSelectTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        names = (*self.object_names, self.config.toolbox_name)
        return {
            'positions_env_m': ObjectPositions(names),
            'orientations_env_xyzw': ObjectOrientations(names),
            'target_length_m': LayoutParameters(('target_length_m',), dtype=torch.float64),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, torch.Tensor]:
        positions_env_m = observation['positions_env_m']
        orientations_env_xyzw = observation['orientations_env_xyzw']
        count = len(self.object_names) + 1
        if (
            positions_env_m.ndim != 3 or positions_env_m.shape[1:] != (count, 3)
            or orientations_env_xyzw.shape != (*positions_env_m.shape[:2], 4)
        ):
            raise ValueError('Toolbox observations must contain every candidate followed by the toolbox')
        target_mask, length_errors_m = match_target(observation['target_length_m'], self.object_lengths_m)
        norms = orientations_env_xyzw.norm(dim=-1, keepdim=True)
        valid = (
            torch.isfinite(positions_env_m).all(dim=(1, 2))
            & torch.isfinite(orientations_env_xyzw).all(dim=(1, 2))
            & (norms.squeeze(-1) > 1e-8).all(dim=1)
            & target_mask.any(dim=1)
        )
        orientations_env_xyzw = orientations_env_xyzw / norms.clamp_min(1e-8)
        toolbox_inverse_env_xyzw = orientations_env_xyzw[:, -1:, :] * positions_env_m.new_tensor((-1, -1, -1, 1))
        lower_toolbox_m = positions_env_m.new_tensor(self.config.interior_lower_toolbox_m)
        upper_toolbox_m = positions_env_m.new_tensor(self.config.interior_upper_toolbox_m)
        containments = []
        occupancies = []
        for index, vertices_m in enumerate(self.object_vertices_m):
            vertices_object_m = positions_env_m.new_tensor(vertices_m).unsqueeze(0).expand(positions_env_m.shape[0], -1, -1)
            vertices_env_m = _rotate(
                orientations_env_xyzw[:, index:index + 1].expand(-1, len(vertices_m), -1), vertices_object_m,
            ) + positions_env_m[:, index:index + 1]
            vertices_toolbox_m = _rotate(
                toolbox_inverse_env_xyzw.expand(-1, len(vertices_m), -1), vertices_env_m - positions_env_m[:, -1:],
            )
            minimum_toolbox_m = vertices_toolbox_m.amin(dim=1)
            maximum_toolbox_m = vertices_toolbox_m.amax(dim=1)
            containments.append((
                (minimum_toolbox_m >= lower_toolbox_m) & (maximum_toolbox_m <= upper_toolbox_m)
            ).all(dim=-1))
            occupancies.append((
                (maximum_toolbox_m > lower_toolbox_m) & (minimum_toolbox_m < upper_toolbox_m)
            ).all(dim=-1))
        inside = torch.stack(containments, dim=1) & valid[:, None]
        occupied = torch.stack(occupancies, dim=1)
        return {
            'success': (inside & target_mask).any(dim=1) & ~(occupied & ~target_mask).any(dim=1),
            'inside': inside,
            'length_errors_m': length_errors_m,
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        return self._measure(observation)['success']

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        values = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        success = bool(values['success'][0])
        selected = values['inside'][0].nonzero().flatten()
        metrics = ({'length_error_m': float(values['length_errors_m'][0, selected.item()])}
                   if selected.numel() == 1 else {})
        return EvaluationResult(
            success=success, progress=float(success),
            metrics=metrics,
            failure_reason=None if success else (
                'The requested screwdriver must be inside the toolbox and all other candidates outside'
            ),
        )


@dataclass(frozen=True, slots=True)
class ScrewdriverLengthGoal:
    object_names: tuple[str, ...]
    object_lengths_m: tuple[float, ...]
    absolute_error_tolerance_m: float
    lane_axis_index: int

    def answer_fields(self) -> tuple[str, ...]:
        return tuple(f"lane_{index + 1}" for index in range(len(self.object_names)))

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            field: AnswerField(
                f"Tip-to-handle-end length of the screwdriver initially in lane {index}.", AnswerUnit.LENGTH,
            )
            for index, field in enumerate(self.answer_fields(), start=1)
        }

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {"positions_env_m": ObjectPositions(self.object_names)}

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        return torch.zeros(observation["positions_env_m"].shape[0], dtype=torch.bool,
                           device=observation["positions_env_m"].device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(
            success=False, progress=0.0, metrics={"report_coverage": 0.0},
            failure_reason="No length estimates submitted",
        )

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        labels = self.answer_fields()
        if set(answers) != set(labels):
            raise ValueError("Submit exactly one estimate for each measurement lane")
        ordered = sorted(zip(self.object_names, self.object_lengths_m, strict=True),
                         key=lambda item: layout.assets[item[0]].position_m[self.lane_axis_index])
        metrics = {"report_coverage": 1.0}
        absolute_errors_m = []
        relative_errors = []
        for label, (_, length_m) in zip(labels, ordered, strict=True):
            estimate_m = answers[label]
            if not math.isfinite(estimate_m) or estimate_m < 0:
                raise ValueError("Length estimates must be finite and non-negative")
            signed_error_m = estimate_m - length_m
            absolute_error_m = abs(signed_error_m)
            relative_error = absolute_error_m / length_m
            absolute_errors_m.append(absolute_error_m)
            relative_errors.append(relative_error)
            metrics.update({
                f"{label}_estimated_length_m": estimate_m,
                f"{label}_true_length_m": length_m,
                f"{label}_signed_error_m": signed_error_m,
                f"{label}_absolute_error_m": absolute_error_m,
                f"{label}_relative_error": relative_error,
            })
        correct_count = sum(error <= self.absolute_error_tolerance_m + 1e-12 for error in absolute_errors_m)
        metrics.update({
            "mean_absolute_error_m": sum(absolute_errors_m) / len(labels),
            "maximum_absolute_error_m": max(absolute_errors_m),
            "mean_relative_error": sum(relative_errors) / len(labels),
            "within_tolerance_count": float(correct_count),
        })
        success = correct_count == len(labels)
        return EvaluationResult(
            success=success, progress=correct_count / len(labels), metrics=metrics,
            failure_reason=None if success else "Length estimates exceed the configured absolute error tolerance",
        )


class LengthSelectTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        values = self.goal._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        target_mask, _ = match_target(observation["target_length_m"], self.goal.object_lengths_m)
        return {self.goal.object_names[index]: {"inside_toolbox": bool(values["inside"][0, index])}
                for index in target_mask.nonzero().flatten().tolist()}

    config: LengthSelectTaskConfig
    objects: RigidObjects
    goal: ToolboxGoal | ScrewdriverLengthGoal

    def __init__(self, config: LengthSelectTaskConfig, objects: RigidObjects) -> None:
        if config.toolbox_name not in objects.assets or not objects.assets[config.toolbox_name].kinematic:
            raise ValueError('The toolbox must be a kinematic asset in the object set')
        names = tuple(name for name in objects.assets if name != config.toolbox_name)
        if len(names) < 2 or any(objects.assets[name].kinematic for name in names):
            raise ValueError('Length selection requires at least two dynamic screwdriver candidates')
        sizes_m = tuple(objects.metadata[name].size for name in names)
        lengths_m = tuple(size[2] for size in sizes_m)
        if any(math.isclose(a, b, rel_tol=0, abs_tol=1e-6)
               for index, a in enumerate(lengths_m) for b in lengths_m[index + 1:]):
            raise ValueError('Screwdrivers must have distinct lengths (local Z dimension)')
        lane_length_m, lane_width_m = config.measurement_lane_size_m
        if any(size[2] > lane_length_m or size[1] > lane_width_m for size in sizes_m):
            raise ValueError('Each screwdriver must fit in a measurement lane')
        interior_size_m = tuple(b - a for a, b in zip(
            config.interior_lower_toolbox_m, config.interior_upper_toolbox_m, strict=True,
        ))
        if any(a >= b for size_m in sizes_m for a, b in zip(
            (size_m[2], size_m[1], size_m[0]), interior_size_m, strict=True,
        )):
            raise ValueError('Every screwdriver must fit horizontally inside the toolbox')
        if config.evaluation.mode == EvaluationMode.QA:
            goal = ScrewdriverLengthGoal(
                names, lengths_m, config.qa.absolute_error_tolerance_m,
                1 - config.measurement_axis_index,
            )
        else:
            vertices_m = []
            for name in names:
                mesh = objects.planning_mesh(name, 0.001)
                if mesh is None:
                    raise ValueError(f'{name} must have collision geometry for containment scoring')
                vertices_m.append(tuple(tuple(float(v) for v in vertex) for vertex in mesh.vertices_m))
            goal = ToolboxGoal(names, tuple(vertices_m), lengths_m, config)
        super().__init__(
            task_id=config.task, config=config, objects=objects,
            goal=goal,
        )

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            target_length_cm=AnswerUnit.LENGTH.format(layout.parameters['target_length_m']),
            measurement_axis=self.config.measurement_axis.upper(),
            lane_axis='XY'[1 - self.config.measurement_axis_index],
            qa_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa.absolute_error_tolerance_m),
        )

    def _toolbox_placement(self, context: PlacementContext) -> AssetPlacement:
        toolbox_height_m = self.metadata[self.config.toolbox_name].size[2]
        return AssetPlacement(
            position_m=(*self.config.toolbox_position_env_xy_m, context.table_top_z_m + toolbox_height_m / 2),
            orientation_xyzw=(0, 0, 0, 1),
        )

    def _half_extents_env_m(self, name: str, placement: AssetPlacement) -> tuple[float, float, float]:
        axes_env = tuple(rotate_vector_xyzw(placement.orientation_xyzw, axis) for axis in (
            (1, 0, 0), (0, 1, 0), (0, 0, 1),
        ))
        return tuple(sum(abs(axes_env[j][i]) * self.metadata[name].size[j] / 2 for j in range(3)) for i in range(3))

    def _separated(self, name: str, placement: AssetPlacement, other_name: str, other: AssetPlacement) -> bool:
        half_env_m = self._half_extents_env_m(name, placement)
        other_half_env_m = self._half_extents_env_m(other_name, other)
        return any(
            abs(placement.position_m[i] - other.position_m[i])
            >= half_env_m[i] + other_half_env_m[i] + self.config.layout.minimum_object_gap_m
            for i in range(2)
        )

    def _measurement_position_env_m(
        self, length_m: float, lane_offset_m: float, z_env_m: float,
    ) -> tuple[float, float, float]:
        axis = self.config.measurement_axis_index
        position_env_xy_m = list(self.config.measurement_zero_env_xy_m)
        position_env_xy_m[axis] += length_m
        position_env_xy_m[1 - axis] += lane_offset_m
        return (*position_env_xy_m, z_env_m)

    def _measurement_placement(self, context: PlacementContext, name: str, lane_index: int) -> AssetPlacement:
        size_object_m = self.metadata[name].size
        lane_offset_m = (
            lane_index - (len(self.goal.object_names) - 1) / 2
        ) * self.config.measurement_lane_spacing_m
        return AssetPlacement(
            position_m=self._measurement_position_env_m(
                size_object_m[2] / 2, lane_offset_m,
                context.table_top_z_m + size_object_m[0] / 2 + self.config.layout.spawn_clearance_m,
            ),
            orientation_xyzw=quaternion_xyzw_from_rpy(
                0, math.pi / 2, self.config.measurement_axis_index * math.pi / 2,
            ),
        )

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a non-negative integer')
        names = list(self.goal.object_names)
        rng = random.Random(seed)
        rng.shuffle(names)
        assets = {self.config.toolbox_name: self._toolbox_placement(context)}
        assets.update({
            name: self._measurement_placement(context, name, lane_index)
            for lane_index, name in enumerate(names)
        })
        layout = TaskLayout(task_id=self.task_id, seed=seed, assets=assets,
                            parameters={'target_length_m': rng.choice(self.goal.object_lengths_m)})
        self.validate_layout(context, layout)
        return layout

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state or set(layout.parameters) != {'target_length_m'}:
            raise ValueError('Length selection layouts require only target_length_m')
        if not any(math.isclose(layout.parameters['target_length_m'], value, rel_tol=0, abs_tol=1e-9)
                   for value in self.goal.object_lengths_m):
            raise ValueError('Target length must match a candidate')

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        if layout.assets[self.config.toolbox_name] != self._toolbox_placement(context):
            raise ValueError('Toolbox placement must match the configured fixed pose')
        for name, placement in layout.assets.items():
            half_env_m = self._half_extents_env_m(name, placement)
            if name == self.config.toolbox_name:
                bounds = tuple((
                    context.table.position_m[i] - context.table.size_m[i] / 2,
                    context.table.position_m[i] + context.table.size_m[i] / 2,
                ) for i in range(2))
            else:
                bounds = (context.x_range_m, context.y_range_m)
                lane_axis = 1 - self.config.measurement_axis_index
                lane_index = round(
                    (placement.position_m[lane_axis] - self.config.measurement_zero_env_xy_m[lane_axis])
                    / self.config.measurement_lane_spacing_m + (len(self.goal.object_names) - 1) / 2
                )
                if (not 0 <= lane_index < len(self.goal.object_names)
                        or placement != self._measurement_placement(context, name, lane_index)):
                    raise ValueError('Screwdrivers must occupy parallel lanes with their blade tips aligned to zero')
            if any(
                not a <= placement.position_m[i] - half_env_m[i] <= placement.position_m[i] + half_env_m[i] <= b
                for i, (a, b) in enumerate(bounds)
            ):
                raise ValueError(f'{name} extends beyond its placement area')
            if any(
                not self._separated(name, placement, other_name, other)
                for other_name, other in layout.assets.items() if other_name != name
            ):
                raise ValueError(f'{name} overlaps another asset or violates the configured gap')

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        lane_width_m = self.config.measurement_lane_size_m[1]
        count = len(self.goal.object_names)
        axis = self.config.measurement_axis_index
        axis_yaw_env_rad = axis * math.pi / 2
        orientation_env_xyzw = quaternion_xyzw_from_rpy(0, 0, axis_yaw_env_rad)
        red = (0.85, 0.06, 0.04)
        black = (0.03, 0.03, 0.03)
        z_env_m = context.table_top_z_m + 0.0003
        span_m = (count - 1) * self.config.measurement_lane_spacing_m + lane_width_m
        axis_offset_m = -span_m / 2 - 0.025
        axis_length_m = self.config.measurement_axis_length_m
        cuboids = [VisualCuboid(
            self._measurement_position_env_m(0, (axis_offset_m + span_m / 2) / 2, z_env_m),
            (0.004, span_m / 2 - axis_offset_m, 0.0002), orientation_env_xyzw, red,
        ), VisualCuboid(
            self._measurement_position_env_m(axis_length_m / 2, axis_offset_m, z_env_m),
            (axis_length_m, 0.002, 0.0002), orientation_env_xyzw, black,
        )]
        for cm in range(round(axis_length_m * 100) + 1):
            tick_length_m = 0.014 if cm % 5 == 0 else 0.007
            cuboids.append(VisualCuboid(
                self._measurement_position_env_m(cm / 100, axis_offset_m - tick_length_m / 2, z_env_m),
                (0.0015, tick_length_m, 0.0002), orientation_env_xyzw, black,
            ))
            if cm % 5 == 0:
                cuboids.extend(_measurement_label(
                    str(cm), self._measurement_position_env_m(cm / 100, axis_offset_m - 0.030, z_env_m),
                ))
        cuboids.extend(_measurement_label(
            "cm", self._measurement_position_env_m(axis_length_m + 0.045, axis_offset_m - 0.030, z_env_m),
        ))
        for angle in (-math.pi / 4, math.pi / 4):
            cuboids.append(VisualCuboid(
                self._measurement_position_env_m(
                    axis_length_m + 0.008, axis_offset_m - math.sin(angle) * 0.006, z_env_m,
                ),
                (0.017, 0.002, 0.0002),
                quaternion_xyzw_from_rpy(0, 0, axis_yaw_env_rad + (1 - 2 * axis) * angle), black,
            ))
        return TaskVisuals(assistance_cuboids=tuple(cuboids))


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
