import json
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

import torch
from pydantic import Field, model_validator

from robometricx.config.base import (
    FrozenModel,
    Name,
    Position2,
    PositiveFloat,
    PositiveInt,
    Quaternion,
    UnitIntervalFloat,
    require_unit_quaternion,
)
from robometricx.config.models.robot import TaskObjectPlacementArea
from robometricx.tasks.common.answers import AnswerUnit
from robometricx.skills.geometry import (
    conjugate_quaternion_xyzw,
    multiply_quaternions_xyzw,
    quaternion_xyzw_from_rpy,
    rotate_vector_xyzw,
)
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
from robometricx.tasks.common.selection_region import match_target
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid


type SizeAxisObject = Literal['x', 'y', 'z']


class SurfacePlacementConfig(FrozenModel):
    type: Literal['surface']


class BoreInsertionConfig(FrozenModel):
    type: Literal['insertion']
    minimum_insertion_depth_m: PositiveFloat


class BoreInterior(FrozenModel):
    inner_depth_m: PositiveFloat
    bore_radius_m: PositiveFloat
    floor_thickness_m: PositiveFloat


class CupRulerConfig(FrozenModel):
    gap_m: PositiveFloat
    height_m: PositiveFloat
    width_m: PositiveFloat
    thickness_m: PositiveFloat
    tick_interval_cm: PositiveInt
    label_interval_cm: PositiveInt
    minor_tick_length_m: PositiveFloat
    major_tick_length_m: PositiveFloat
    stroke_width_m: PositiveFloat
    mark_depth_m: PositiveFloat
    label_width_m: PositiveFloat
    label_height_m: PositiveFloat
    label_spacing_m: PositiveFloat
    label_margin_m: PositiveFloat
    background_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    mark_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]

    @model_validator(mode='after')
    def validate_geometry(self) -> Self:
        if self.label_interval_cm % self.tick_interval_cm:
            raise ValueError('Ruler labels must align with tick intervals')
        if not math.isclose(self.height_m * 100 / self.tick_interval_cm,
                            round(self.height_m * 100 / self.tick_interval_cm), abs_tol=1e-9):
            raise ValueError('Ruler height must contain a whole number of tick intervals')
        if not self.stroke_width_m <= self.minor_tick_length_m <= self.major_tick_length_m <= self.width_m:
            raise ValueError('Ruler tick lengths must fit within its width')
        if not self.label_height_m / 2 <= self.label_margin_m < self.height_m / 2:
            raise ValueError('Ruler label margins must contain the label height')
        return self


class CupHeightQAConfig(QAToleranceConfig):
    height_tolerance_m: PositiveFloat


class MetricSelectTaskConfig(TaskConfig):
    size_axis_object: SizeAxisObject
    candidate_orientation_env_xyzw: Quaternion
    fixture_name: Name
    fixture_position_env_xy_m: Position2
    destination: Annotated[SurfacePlacementConfig | BoreInsertionConfig, Field(discriminator='type')]
    ruler: CupRulerConfig | None = None
    candidate_placement_area: TaskObjectPlacementArea | None = None
    qa: CupHeightQAConfig | None = None

    @model_validator(mode='after')
    def _validate_orientation(self) -> Self:
        if EvaluationMode.QA in self.instructions and self.qa is None:
            raise ValueError('QA instructions require QA scoring settings')
        require_unit_quaternion(self.candidate_orientation_env_xyzw, 'candidate_orientation_env_xyzw')
        if EvaluationMode.VISUAL_ASSISTED in self.instructions and self.ruler is None:
            raise ValueError('Visual-assisted size selection requires ruler settings')
        return self


def rotate_vectors(orientation_xyzw: torch.Tensor, vectors_m: torch.Tensor) -> torch.Tensor:
    imaginary = orientation_xyzw[..., :3]
    cross = 2 * torch.linalg.cross(imaginary, vectors_m)
    return vectors_m + orientation_xyzw[..., 3:] * cross + torch.linalg.cross(imaginary, cross)


@dataclass(frozen=True, slots=True)
class SurfaceDestination:
    fixture_size_m: tuple[float, float, float]
    candidate_heights_m: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class InsertionDestination:
    rim_height_fixture_m: float
    bore_radius_m: float
    tip_vertex_indices: tuple[tuple[int, ...], ...]
    config: BoreInsertionConfig

    @classmethod
    def from_objects(
        cls, config: BoreInsertionConfig, objects: RigidObjects, fixture_name: str,
        candidate_vertices_object_m: tuple[tuple[tuple[float, float, float], ...], ...],
    ) -> 'InsertionDestination':
        fixture = objects.assets[fixture_name]
        interior = BoreInterior.model_validate(json.loads(Path(fixture.metadata_path).read_text())['geometry'])
        if not math.isclose(fixture.scale[0], fixture.scale[1]):
            raise ValueError('The insertion opening must have circular XY scaling')
        height_m = objects.metadata[fixture_name].size[2]
        depth_m = interior.inner_depth_m * fixture.scale[2]
        floor_m = interior.floor_thickness_m * fixture.scale[2]
        if not math.isclose(depth_m + floor_m, height_m, abs_tol=1e-6):
            raise ValueError('Interior depth and floor thickness must match the fixture height')
        if config.minimum_insertion_depth_m >= depth_m:
            raise ValueError('Minimum insertion depth must fit the fixture interior')
        tip_vertex_indices = []
        for vertices_object_m in candidate_vertices_object_m:
            tip_height_object_m = min(vertex[2] for vertex in vertices_object_m)
            tip_vertex_indices.append(tuple(
                index for index, vertex in enumerate(vertices_object_m) if vertex[2] == tip_height_object_m
            ))
        return cls(height_m / 2, interior.bore_radius_m * fixture.scale[0], tuple(tip_vertex_indices), config)


@dataclass(frozen=True, slots=True)
class DestinationMeasurements:
    placed: torch.Tensor
    success: torch.Tensor
    metrics: Mapping[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class MetricSelectGoal:
    object_names: tuple[str, ...]
    candidate_sizes_m: tuple[float, ...]
    vertices_object_m: tuple[tuple[tuple[float, float, float], ...], ...]
    fixture_name: str
    destination: SurfaceDestination | InsertionDestination

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        names = (*self.object_names, self.fixture_name)
        return {
            'positions_env_m': ObjectPositions(names), 'orientations_env_xyzw': ObjectOrientations(names),
            'target_size_m': LayoutParameters(('target_size_m',), dtype=torch.float64),
        }

    def _measure_surface(
        self, candidate_bottom_centers_fixture_m: torch.Tensor, target_mask: torch.Tensor,
        destination: SurfaceDestination,
    ) -> DestinationMeasurements:
        centers_fixture_xy_m = candidate_bottom_centers_fixture_m[..., :2]
        half_fixture_xy_m = centers_fixture_xy_m.new_tensor(destination.fixture_size_m[:2]) / 2
        inside = (centers_fixture_xy_m.abs() <= half_fixture_xy_m).all(dim=-1)
        selected_count = inside.sum(dim=1)
        heights_m = centers_fixture_xy_m.new_tensor(destination.candidate_heights_m)
        target_height_m = (target_mask * heights_m).sum(dim=1, keepdim=True)
        height_error_m = (inside * (heights_m - target_height_m).abs()).sum(dim=1)
        placed = (inside & target_mask).any(dim=1)
        return DestinationMeasurements(placed, placed, {
            'selected_count': selected_count,
            'height_error_m': height_error_m,
        })

    def _measure_insertion(
        self, candidate_vertices_fixture_m: tuple[torch.Tensor, ...], up_dot_fixture: torch.Tensor,
        target_mask: torch.Tensor, destination: InsertionDestination,
    ) -> DestinationMeasurements:
        placed, occupied, depths_m, tip_radii_fixture_m = [], [], [], []
        for index, (vertices_fixture_m, tip_indices) in enumerate(zip(
            candidate_vertices_fixture_m, destination.tip_vertex_indices, strict=True,
        )):
            tip_position_fixture_m = vertices_fixture_m[:, tip_indices, :].mean(dim=1)
            depth_m = destination.rim_height_fixture_m - tip_position_fixture_m[:, 2]
            tip_radius_fixture_m = tip_position_fixture_m[:, :2].norm(dim=-1)
            tip_inside = tip_radius_fixture_m <= destination.bore_radius_m
            placed.append((depth_m >= destination.config.minimum_insertion_depth_m)
                          & tip_inside
                          & (vertices_fixture_m[..., 2].amax(dim=1) > destination.rim_height_fixture_m)
                          & (up_dot_fixture[:, index] > torch.finfo(up_dot_fixture.dtype).eps))
            occupied.append(tip_inside & (depth_m > 0))
            depths_m.append(depth_m)
            tip_radii_fixture_m.append(tip_radius_fixture_m)
        target_index = target_mask.int().argmax(dim=1, keepdim=True)
        target_placed = (torch.stack(placed, dim=1) & target_mask).any(dim=1)
        wrong_count = (torch.stack(occupied, dim=1) & ~target_mask).sum(dim=1)
        return DestinationMeasurements(target_placed, target_placed & (wrong_count == 0), {
            'insertion_depth_m': torch.stack(depths_m, dim=1).gather(1, target_index)[:, 0],
            'tip_radial_distance_m': torch.stack(tip_radii_fixture_m, dim=1).gather(1, target_index)[:, 0],
            'upright_error_rad': up_dot_fixture.gather(1, target_index)[:, 0].acos(),
            'wrong_object_count': wrong_count,
        })

    def _measure(
        self, observation: BatchedEvaluatorObservation,
    ) -> tuple[DestinationMeasurements, torch.Tensor]:
        positions_env_m = observation['positions_env_m']
        orientations_env_xyzw = observation['orientations_env_xyzw']
        count = len(self.object_names) + 1
        if (positions_env_m.ndim != 3 or positions_env_m.shape[1:] != (count, 3)
                or orientations_env_xyzw.shape != (*positions_env_m.shape[:2], 4)):
            raise ValueError('Selection observations require every candidate followed by the fixture')
        target_mask, _ = match_target(observation['target_size_m'], self.candidate_sizes_m)
        norms = orientations_env_xyzw.norm(dim=-1, keepdim=True)
        valid = (torch.isfinite(positions_env_m).all(dim=(1, 2))
                 & torch.isfinite(orientations_env_xyzw).all(dim=(1, 2))
                 & (norms.squeeze(-1) > 1e-8).all(dim=1)
                 & target_mask.any(dim=1))
        orientations_env_xyzw = orientations_env_xyzw / norms.clamp_min(1e-8)
        fixture_inverse_env_xyzw = orientations_env_xyzw[:, -1:] * positions_env_m.new_tensor((-1, -1, -1, 1))
        if isinstance(self.destination, SurfaceDestination):
            bottom_centers_object_m = torch.zeros_like(positions_env_m[:, :-1])
            bottom_centers_object_m[..., 2] = -positions_env_m.new_tensor(self.destination.candidate_heights_m) / 2
            bottom_centers_env_m = positions_env_m[:, :-1] + rotate_vectors(
                orientations_env_xyzw[:, :-1], bottom_centers_object_m,
            )
            bottom_centers_fixture_m = rotate_vectors(
                fixture_inverse_env_xyzw.expand(-1, count - 1, -1), bottom_centers_env_m - positions_env_m[:, -1:],
            )
            return self._measure_surface(bottom_centers_fixture_m, target_mask, self.destination), valid
        vertices_fixture_m = []
        for index, vertices in enumerate(self.vertices_object_m):
            vertices_object_m = positions_env_m.new_tensor(vertices).unsqueeze(0).expand(positions_env_m.shape[0], -1, -1)
            vertices_env_m = rotate_vectors(
                orientations_env_xyzw[:, index:index + 1].expand(-1, len(vertices), -1), vertices_object_m,
            ) + positions_env_m[:, index:index + 1]
            vertices_fixture_m.append(rotate_vectors(
                fixture_inverse_env_xyzw.expand(-1, len(vertices), -1), vertices_env_m - positions_env_m[:, -1:],
            ))
        up_object = torch.zeros_like(positions_env_m[:, :-1])
        up_object[..., 2] = 1
        up_env = rotate_vectors(orientations_env_xyzw[:, :-1], up_object)
        up_fixture = rotate_vectors(fixture_inverse_env_xyzw.expand(-1, count - 1, -1), up_env)
        up_dot_fixture = up_fixture[..., 2].clamp(-1, 1)
        return self._measure_insertion(tuple(vertices_fixture_m), up_dot_fixture, target_mask, self.destination), valid

    def check_success(self, observation: BatchedEvaluatorObservation) -> torch.Tensor:
        measurements, valid = self._measure(observation)
        return valid & measurements.success

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        measurements, valid = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        if not bool(valid[0]):
            return EvaluationResult(success=False, progress=0.0, failure_reason='Non-finite candidate or fixture pose',
                                    metrics={})
        placed = bool(measurements.placed[0])
        success = bool(measurements.success[0])
        metrics = {'target_placed': float(placed),
                   **{name: float(value[0]) for name, value in measurements.metrics.items()}}
        if isinstance(self.destination, SurfaceDestination) and metrics['selected_count'] != 1:
            metrics.pop('height_error_m')
        failure_reason = None
        if not success:
            failure_reason = (
                'Place the target cup on the platform'
                if isinstance(self.destination, SurfaceDestination)
                else 'The target candidate does not satisfy the destination conditions'
            )
        return EvaluationResult(
            success=success, progress=float(placed),
            metrics=metrics,
            failure_reason=failure_reason,
        )


class MetricSelectTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        positions_env_m = observation["positions_env_m"]
        orientations_env_xyzw = observation["orientations_env_xyzw"]
        norms = orientations_env_xyzw.norm(dim=-1)
        unit = orientations_env_xyzw / norms[:, None].clamp_min(1e-8)
        fixture_inverse_env_xyzw = unit[-1] * unit.new_tensor((-1, -1, -1, 1))
        fixture_half_size_m = positions_env_m.new_tensor(self.metadata[self.config.fixture_name].size[:2]) / 2
        result = {}
        target_mask, _ = match_target(observation["target_size_m"], self.goal.candidate_sizes_m)
        fixture_valid = bool(positions_env_m[-1].isfinite().all() & orientations_env_xyzw[-1].isfinite().all() & (norms[-1] > 1e-8))
        for index in target_mask.nonzero().flatten().tolist():
            name = self.goal.object_names[index]
            mesh = self.objects.collision_mesh(name)
            vertices_object_m = positions_env_m.new_tensor(mesh.vertices_m)
            vertices_env_m = rotate_vectors(unit[index].expand(len(vertices_object_m), -1), vertices_object_m) + positions_env_m[index]
            vertices_fixture_m = rotate_vectors(fixture_inverse_env_xyzw.expand(len(vertices_object_m), -1), vertices_env_m - positions_env_m[-1])
            valid = fixture_valid and bool(vertices_fixture_m.isfinite().all() & (norms[index] > 1e-8))
            up_dot = 1 - 2 * (unit[index, 0].square() + unit[index, 1].square())
            result[name] = {
                "upright": valid and bool(up_dot >= math.cos(math.radians(5))),
                "inside_region": valid and bool((vertices_fixture_m[:, :2].abs() <= fixture_half_size_m).all()),
            }
        return result

    config: MetricSelectTaskConfig
    objects: RigidObjects
    goal: MetricSelectGoal

    def __init__(self, config: MetricSelectTaskConfig, objects: RigidObjects) -> None:
        if config.fixture_name not in objects.assets or not objects.assets[config.fixture_name].kinematic:
            raise ValueError('The destination fixture must be a kinematic asset')
        names = tuple(name for name in objects.assets if name != config.fixture_name)
        if len(names) < 2 or any(objects.assets[name].kinematic for name in names):
            raise ValueError('Size selection requires at least two dynamic candidates')
        axis_index = ('x', 'y', 'z').index(config.size_axis_object)
        candidate_sizes_m = tuple(objects.metadata[name].size[axis_index] for name in names)
        if any(math.isclose(a, b, rel_tol=0, abs_tol=1e-6)
               for index, a in enumerate(candidate_sizes_m) for b in candidate_sizes_m[index + 1:]):
            raise ValueError('Candidates must have distinct sizes along size_axis_object')
        vertices_object_m: tuple[tuple[tuple[float, float, float], ...], ...] = ()
        destination: SurfaceDestination | InsertionDestination
        match config.destination:
            case SurfacePlacementConfig():
                fixture_size_m = objects.metadata[config.fixture_name].size
                destination = SurfaceDestination(fixture_size_m, tuple(objects.metadata[name].size[2] for name in names))
            case BoreInsertionConfig():
                candidate_vertices_object_m = []
                for name in names:
                    mesh = objects.planning_mesh(name, 0.0001)
                    if mesh is None:
                        raise ValueError(f'{name} requires collision geometry for destination scoring')
                    candidate_vertices_object_m.append(tuple(tuple(float(v) for v in vertex) for vertex in mesh.vertices_m))
                vertices_object_m = tuple(candidate_vertices_object_m)
                if config.destination.minimum_insertion_depth_m >= min(objects.metadata[name].size[2] for name in names):
                    raise ValueError('Minimum insertion depth must fit every candidate local Z length')
                destination = InsertionDestination.from_objects(config.destination, objects, config.fixture_name, vertices_object_m)
        goal = MetricSelectGoal(object_names=names, candidate_sizes_m=candidate_sizes_m, vertices_object_m=vertices_object_m,
                                fixture_name=config.fixture_name, destination=destination)
        if config.evaluation.mode == EvaluationMode.QA:
            from .qa import CupHeightQAGoal
            if config.qa is None or config.size_axis_object != 'z' or not isinstance(destination, SurfaceDestination):
                raise ValueError('Cup-height QA requires surface placement, Z height, and QA settings')
            goal = CupHeightQAGoal(names, candidate_sizes_m, vertices_object_m, config.fixture_name, destination,
                                   config.qa)
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        parameters = {'target_size_cm': AnswerUnit.LENGTH.format(layout.parameters['target_size_m']),
                      'cup_count': len(self.goal.object_names)}
        if isinstance(self.config.destination, BoreInsertionConfig):
            parameters['minimum_insertion_depth_cm'] = AnswerUnit.LENGTH.format(self.config.destination.minimum_insertion_depth_m)
        if self.config.qa is not None:
            parameters['qa_tolerance_cm'] = AnswerUnit.LENGTH.format(self.config.qa.height_tolerance_m)
        return self.instruction.format(**parameters)

    def _fixture_placement(self, context: PlacementContext) -> AssetPlacement:
        return AssetPlacement(
            position_m=(*self.config.fixture_position_env_xy_m,
                        context.table_top_z_m + self.metadata[self.config.fixture_name].size[2] / 2),
            orientation_xyzw=(0, 0, 0, 1),
        )

    def _half_extents_env_m(self, name: str, orientation_env_xyzw: Quaternion) -> tuple[float, float, float]:
        axes_env = tuple(rotate_vector_xyzw(orientation_env_xyzw, axis) for axis in (
            (1, 0, 0), (0, 1, 0), (0, 0, 1),
        ))
        return tuple(sum(abs(axes_env[j][i]) * self.metadata[name].size[j] / 2 for j in range(3)) for i in range(3))

    def _separated(self, name: str, placement: AssetPlacement, other_name: str, other: AssetPlacement) -> bool:
        half_env_m = self._half_extents_env_m(name, placement.orientation_xyzw)
        other_half_env_m = self._half_extents_env_m(other_name, other.orientation_xyzw)
        return any(
            abs(placement.position_m[i] - other.position_m[i])
            >= half_env_m[i] + other_half_env_m[i] + self.config.layout.minimum_object_gap_m
            for i in range(2)
        )

    def _validate_visual_assistance(self) -> CupRulerConfig:
        ruler = self.config.ruler
        if ruler is None:
            raise ValueError('This task configuration does not define a ruler')
        x, y, _, _ = self.config.candidate_orientation_env_xyzw
        if not math.isclose(x, 0.0, abs_tol=1e-9) or not math.isclose(y, 0.0, abs_tol=1e-9):
            raise ValueError('Visual candidates must remain upright')
        if ruler.height_m < max(self.metadata[name].size[2] for name in self.goal.object_names):
            raise ValueError('Visual rulers must cover every candidate height')
        return ruler

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        if self.config.evaluation.mode != EvaluationMode.VISUAL_ASSISTED:
            return TaskVisuals()
        ruler = self._validate_visual_assistance()
        names = self.goal.object_names
        half_extents_m = {
            name: self._half_extents_env_m(name, layout.assets[name].orientation_xyzw)
            for name in names
        }
        table_z_m = context.table_top_z_m
        identity = (0.0, 0.0, 0.0, 1.0)
        cuboids = []
        for name in names:
            height_m = ruler.height_m
            width_m = ruler.width_m
            ruler_x_m = (
                layout.assets[name].position_m[0] - half_extents_m[name][0]
                - ruler.gap_m - width_m / 2
            )
            ruler_y_m = layout.assets[name].position_m[1]
            cuboids.append(VisualCuboid(
                (ruler_x_m, ruler_y_m, table_z_m + height_m / 2),
                (width_m, ruler.thickness_m, height_m), identity, ruler.background_color,
            ))
            for side in (-1, 1):
                face_y_m = ruler_y_m + side * (ruler.thickness_m + ruler.mark_depth_m) / 2
                x_sign = -side
                ticks_m = [cm / 100 for cm in range(0, round(height_m * 100) + 1, ruler.tick_interval_cm)]
                for tick_m in ticks_m:
                    label_step = tick_m * 100 / ruler.label_interval_cm
                    major = math.isclose(label_step, round(label_step))
                    color = ruler.mark_color
                    tick_width_m = ruler.major_tick_length_m if major else ruler.minor_tick_length_m
                    stroke_m = ruler.stroke_width_m
                    cuboids.append(VisualCuboid(
                        (ruler_x_m + x_sign * (-width_m / 2 + tick_width_m / 2), face_y_m, table_z_m + tick_m),
                        (tick_width_m, ruler.mark_depth_m, stroke_m), identity, color,
                    ))
                    if major:
                        label_z_m = table_z_m + min(max(tick_m, ruler.label_margin_m), height_m - ruler.label_margin_m)
                        for digit_index, digit in enumerate(str(round(tick_m * 100))):
                            cuboids.extend(self._ruler_digit(
                                digit, ruler_x_m + x_sign * digit_index * ruler.label_spacing_m,
                                face_y_m, label_z_m, ruler, x_sign, color,
                            ))
        return TaskVisuals(assistance_cuboids=tuple(cuboids))

    @staticmethod
    def _ruler_digit(digit: str, x_m: float, y_m: float, z_m: float, ruler: CupRulerConfig,
                     x_sign: int, color: tuple[float, float, float]) -> tuple[VisualCuboid, ...]:
        segments = {
            '0': 'abcedf', '1': 'bc', '2': 'abged', '3': 'abgcd',
            '4': 'fgbc', '5': 'afgcd', '6': 'afgecd', '7': 'abc',
            '8': 'abcdefg', '9': 'abfgcd',
        }
        geometry = {
            'a': (0, 0.5, ruler.label_width_m, ruler.stroke_width_m),
            'g': (0, 0, ruler.label_width_m, ruler.stroke_width_m),
            'd': (0, -0.5, ruler.label_width_m, ruler.stroke_width_m),
            'f': (-0.5, 0.25, ruler.stroke_width_m, ruler.label_height_m / 2),
            'b': (0.5, 0.25, ruler.stroke_width_m, ruler.label_height_m / 2),
            'e': (-0.5, -0.25, ruler.stroke_width_m, ruler.label_height_m / 2),
            'c': (0.5, -0.25, ruler.stroke_width_m, ruler.label_height_m / 2),
        }
        return tuple(VisualCuboid(
            (x_m + x_sign * geometry[segment][0] * ruler.label_width_m, y_m,
             z_m + geometry[segment][1] * ruler.label_height_m),
            (geometry[segment][2], ruler.mark_depth_m, geometry[segment][3]),
            (0, 0, 0, 1), color,
        ) for segment in segments[digit])

    def _candidate_bounds(self, context: PlacementContext) -> tuple[tuple[float, float], ...]:
        area = self.config.candidate_placement_area or context
        return tuple((max(robot_bounds[0], task_bounds[0]), min(robot_bounds[1], task_bounds[1])) for robot_bounds, task_bounds in zip(
            (context.x_range_m, context.y_range_m),
            (area.x_range_m, area.y_range_m), strict=True,
        ))

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a non-negative integer')
        rng = random.Random(seed)
        parameters = {'target_size_m': rng.choice(self.goal.candidate_sizes_m)}
        names = sorted(self.goal.object_names, key=lambda name: max(self.metadata[name].size), reverse=True)
        for _ in range(self.config.layout.layout_sampling_attempts):
            assets = {self.config.fixture_name: self._fixture_placement(context)}
            for name in names:
                for _ in range(self.config.layout.sampling_attempts_per_object):
                    orientation_env_xyzw = multiply_quaternions_xyzw(
                        quaternion_xyzw_from_rpy(0, 0, rng.uniform(-math.pi, math.pi)),
                        self.config.candidate_orientation_env_xyzw,
                    )
                    half_env_m = self._half_extents_env_m(name, orientation_env_xyzw)
                    bounds_env_m = self._candidate_bounds(context)
                    if any(b - a < 2 * half_env_m[i] for i, (a, b) in enumerate(bounds_env_m)):
                        continue
                    placement = AssetPlacement(
                        position_m=(
                            *(rng.uniform(a + half_env_m[i], b - half_env_m[i]) for i, (a, b) in enumerate(bounds_env_m)),
                            context.table_top_z_m + half_env_m[2] + self.config.layout.spawn_clearance_m,
                        ), orientation_xyzw=orientation_env_xyzw,
                    )
                    if all(self._separated(name, placement, other_name, other) for other_name, other in assets.items()):
                        assets[name] = placement
                        break
                else:
                    break
            if len(assets) == len(self.assets):
                layout = TaskLayout(task_id=self.task_id, seed=seed, assets=assets, parameters=parameters)
                self.validate_layout(context, layout)
                return layout
        raise RuntimeError(f'Could not sample {self.task_id} layout for seed {seed}')

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state or set(layout.parameters) != {'target_size_m'}:
            raise ValueError('Size selection layouts require only target_size_m')
        if not any(math.isclose(layout.parameters['target_size_m'], value, rel_tol=0, abs_tol=1e-9)
                   for value in self.goal.candidate_sizes_m):
            raise ValueError('Target size must match a candidate')

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        if layout.assets[self.config.fixture_name] != self._fixture_placement(context):
            raise ValueError('Destination fixture must match its configured tabletop pose')
        for name, placement in layout.assets.items():
            half_env_m = self._half_extents_env_m(name, placement.orientation_xyzw)
            if name == self.config.fixture_name:
                bounds_env_m = tuple((
                    context.table.position_m[i] - context.table.size_m[i] / 2,
                    context.table.position_m[i] + context.table.size_m[i] / 2,
                ) for i in range(2))
            else:
                bounds_env_m = self._candidate_bounds(context)
                yaw_orientation_env_xyzw = multiply_quaternions_xyzw(
                    placement.orientation_xyzw, conjugate_quaternion_xyzw(self.config.candidate_orientation_env_xyzw),
                )
                if any(abs(component) > 1e-6 for component in yaw_orientation_env_xyzw[:2]):
                    raise ValueError('Candidate initial pose must equal the configured orientation plus environment yaw')
                if not math.isclose(
                    placement.position_m[2], context.table_top_z_m + half_env_m[2] + self.config.layout.spawn_clearance_m,
                    abs_tol=1e-9,
                ):
                    raise ValueError('Candidates must start on the tabletop')
            if any(not a <= placement.position_m[i] - half_env_m[i] <= placement.position_m[i] + half_env_m[i] <= b
                   for i, (a, b) in enumerate(bounds_env_m)):
                raise ValueError(f'{name} extends beyond its placement area')
            if any(not self._separated(name, placement, other_name, other)
                   for other_name, other in layout.assets.items() if other_name != name):
                raise ValueError(f'{name} violates the minimum object gap')
