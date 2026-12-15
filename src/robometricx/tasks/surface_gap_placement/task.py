"""Two movable cuboids with a translation-invariant surface-gap goal."""

import math
import random
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from typing import Self

import torch
from pydantic import model_validator
from torch import Tensor

from robometricx.config.base import FiniteFloat, FrozenModel, Position2, PositiveFloat, PositiveInt
from robometricx.config.models.scene import SceneConfig
from robometricx.skills.geometry import offset_z_env
from robometricx.skills.models import Pick, Place, Pose, SkillRequest, Transport, Zero
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectOrientations, ObjectPositions, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid

PARAMETERS = ("target_gap_m", "line_y_env_m")
CORNER_SIGNS = tuple(product((-1, 1), repeat=3))
EDGES = tuple((i, j) for i, a in enumerate(CORNER_SIGNS)
              for j, b in enumerate(CORNER_SIGNS) if i < j and sum(x != y for x, y in zip(a, b)) == 1)


def cuboid_geometry(
    object_positions_env_m: Tensor, object_orientations_env_xyzw: Tensor, sizes_m: Tensor,
) -> tuple[Tensor, Tensor]:
    quaternion = object_orientations_env_xyzw / object_orientations_env_xyzw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = quaternion.unbind(-1)
    object_rotations_env = torch.stack((
        1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
        2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y),
    ), dim=-1).reshape(*quaternion.shape[:-1], 3, 3)
    vertices_object_m = sizes_m[..., None, :] * sizes_m.new_tensor(CORNER_SIGNS) / 2
    vertices_env_m = vertices_object_m @ object_rotations_env.transpose(-1, -2) + object_positions_env_m[..., None, :]
    return vertices_env_m, object_rotations_env


def _vertex_box_distance(
    vertices_env_m: Tensor, box_position_env_m: Tensor, box_rotation_env: Tensor, half_size_m: Tensor,
) -> Tensor:
    vertices_box_m = (vertices_env_m - box_position_env_m[:, None]) @ box_rotation_env
    return (vertices_box_m.abs() - half_size_m).clamp_min(0).norm(dim=-1).amin(-1)


def _edge_distances(first_vertices_env_m: Tensor, second_vertices_env_m: Tensor) -> Tensor:
    start_indices, end_indices = zip(*EDGES)
    first_start_env_m = first_vertices_env_m[:, start_indices, None, :]
    second_start_env_m = second_vertices_env_m[:, None, start_indices, :]
    first_delta_env_m = first_vertices_env_m[:, end_indices, None, :] - first_start_env_m
    second_delta_env_m = second_vertices_env_m[:, None, end_indices, :] - second_start_env_m
    offset_env_m = first_start_env_m - second_start_env_m
    a = first_delta_env_m.square().sum(-1)
    b = (first_delta_env_m * second_delta_env_m).sum(-1)
    c = second_delta_env_m.square().sum(-1)
    d = (first_delta_env_m * offset_env_m).sum(-1)
    e = (second_delta_env_m * offset_env_m).sum(-1)
    denominator = a*c - b*b
    nonparallel = denominator > 1e-7 * a*c
    safe_denominator = torch.where(nonparallel, denominator, torch.ones_like(denominator))
    s = (b*e - c*d) / safe_denominator
    t = (a*e - b*d) / safe_denominator
    interior = nonparallel & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    interior_distance = (offset_env_m + s[..., None]*first_delta_env_m - t[..., None]*second_delta_env_m).norm(dim=-1)
    candidates = [torch.where(interior, interior_distance, float('inf'))]
    for endpoint in (0, 1):
        t = ((e + endpoint*b) / c).clamp(0, 1)
        s = ((endpoint*b - d) / a).clamp(0, 1)
        candidates.extend((
            (offset_env_m + endpoint*first_delta_env_m - t[..., None]*second_delta_env_m).norm(dim=-1),
            (offset_env_m + s[..., None]*first_delta_env_m - endpoint*second_delta_env_m).norm(dim=-1),
        ))
    return torch.stack(candidates).amin(dim=(0, 2, 3))


def surface_distance(
    object_positions_env_m: Tensor, vertices_env_m: Tensor, object_rotations_env: Tensor, sizes_m: Tensor,
) -> Tensor:
    first_axes_env = object_rotations_env[:, 0].transpose(-1, -2)
    second_axes_env = object_rotations_env[:, 1].transpose(-1, -2)
    cross_axes_env = torch.linalg.cross(first_axes_env[:, :, None], second_axes_env[:, None, :], dim=-1).flatten(1, 2)
    axes_env = torch.cat((first_axes_env, second_axes_env, cross_axes_env), dim=1)
    first_projections_m = vertices_env_m[:, 0] @ axes_env.transpose(-1, -2)
    second_projections_m = vertices_env_m[:, 1] @ axes_env.transpose(-1, -2)
    separated = ((first_projections_m.amin(1) > second_projections_m.amax(1))
                 | (second_projections_m.amin(1) > first_projections_m.amax(1))).any(-1)
    distances_m = torch.stack((
        _vertex_box_distance(vertices_env_m[:, 0], object_positions_env_m[:, 1], object_rotations_env[:, 1], sizes_m[1] / 2),
        _vertex_box_distance(vertices_env_m[:, 1], object_positions_env_m[:, 0], object_rotations_env[:, 0], sizes_m[0] / 2),
        _edge_distances(vertices_env_m[:, 0], vertices_env_m[:, 1]),
    )).amin(0)
    return torch.where(separated, distances_m, 0.0)


class SurfaceGapQAConfig(FrozenModel):
    absolute_error_tolerance_m: PositiveFloat


class SurfaceGapPlacementTaskConfig(TaskConfig):
    qa: SurfaceGapQAConfig
    target_gap_range_cm: tuple[PositiveInt, PositiveInt]
    initial_gap_range_m: tuple[PositiveFloat, PositiveFloat]
    initial_gap_difference_m: PositiveFloat
    pair_center_x_range_env_m: Position2
    pair_center_y_range_env_m: Position2
    line_x_env_m: FiniteFloat
    line_y_range_env_m: Position2
    line_length_m: PositiveFloat
    gap_tolerance_m: PositiveFloat
    lateral_tolerance_m: PositiveFloat
    measurement_tick_spacing_m: PositiveFloat
    measurement_label_every: PositiveInt
    ruler_offset_m: PositiveFloat

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        for name in ("target_gap_range_cm", "initial_gap_range_m", "pair_center_x_range_env_m",
                     "pair_center_y_range_env_m", "line_y_range_env_m"):
            if getattr(self, name)[0] > getattr(self, name)[1]:
                raise ValueError(f"{name} must be ordered")
        if self.target_gap_range_cm[0] / 100 <= self.gap_tolerance_m:
            raise ValueError("Target gaps must exceed the gap tolerance")
        if self.initial_gap_difference_m <= self.gap_tolerance_m:
            raise ValueError("Initial gaps must differ from the target by more than the tolerance")
        for target_cm in range(self.target_gap_range_cm[0], self.target_gap_range_cm[1] + 1):
            if max(abs(endpoint - target_cm / 100) for endpoint in self.initial_gap_range_m) <= self.initial_gap_difference_m:
                raise ValueError("Initial gap range must permit every target")
        if not math.isclose(self.line_length_m / self.measurement_tick_spacing_m,
                            round(self.line_length_m / self.measurement_tick_spacing_m), abs_tol=1e-8):
            raise ValueError("Line length must contain a whole number of ruler intervals")
        return self


@dataclass(frozen=True, slots=True)
class SurfaceGapGoal:
    object_names: tuple[str, ...]
    sizes_m: tuple[tuple[float, float, float], ...]
    config: SurfaceGapPlacementTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions_env_m": ObjectPositions(self.object_names),
            "orientations_env_xyzw": ObjectOrientations(self.object_names),
            "parameters": LayoutParameters(PARAMETERS),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        positions_env_m = observation["positions_env_m"]
        orientations_env_xyzw = observation["orientations_env_xyzw"]
        target_gap_m, line_y_env_m = observation["parameters"].unbind(-1)
        sizes_m = positions_env_m.new_tensor(self.sizes_m)
        vertices_env_m, rotations_env = cuboid_geometry(positions_env_m, orientations_env_xyzw, sizes_m)
        gap_m = surface_distance(positions_env_m, vertices_env_m, rotations_env, sizes_m)
        gap_error_m = (gap_m - target_gap_m).abs()
        lateral_errors_m = (positions_env_m[..., 1] - line_y_env_m[:, None]).abs()
        finite = torch.stack(tuple(value.flatten(1).isfinite().all(-1) for value in observation.values())).all(0)
        valid = finite & (orientations_env_xyzw.norm(dim=-1) > 1e-8).all(-1)
        epsilon = 1e-7
        gap_ok = gap_error_m <= self.config.gap_tolerance_m + epsilon
        alignment_ok = (lateral_errors_m <= self.config.lateral_tolerance_m + epsilon).all(-1)
        gap_progress = (1 - gap_error_m / self.config.gap_tolerance_m).clamp_min(0)
        lateral_progress = (1 - lateral_errors_m / self.config.lateral_tolerance_m).clamp_min(0).amin(-1)
        return {
            "success": valid & gap_ok & alignment_ok,
            "gap_m": gap_m, "gap_error_m": gap_error_m,
            "target_gap_m": target_gap_m,
            **{f"{name}_lateral_error_m": lateral_errors_m[:, index]
               for index, name in enumerate(self.object_names)},
            "gap_ok": gap_ok, "alignment_ok": alignment_ok,
            "progress_score": 100 * (0.5 * gap_progress + 0.5 * lateral_progress),
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not value.isfinite().all() for value in observation.values()):
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason="Non-finite surface-gap observation")
        values = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        success = bool(values["success"][0])
        metrics = {name: float(value[0]) for name, value in values.items()
                   if name not in ("success", "progress_score")}
        progress = float(values["progress_score"][0]) / 100
        return EvaluationResult(success=success, progress=progress, metrics=metrics,
                                failure_reason=None if success else "Surface gap or line alignment exceeds tolerance")


@dataclass(frozen=True, slots=True)
class SurfaceGapGeometryGoal:
    object_names: tuple[str, ...]
    sizes_m: tuple[tuple[float, float, float], ...]
    tolerance_m: float

    def answer_fields(self) -> tuple[str, ...]:
        return (*(f"cube_{index}_edge_m" for index in range(1, len(self.object_names) + 1)), "line_y_env_m")

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            **{f"cube_{index}_edge_m": AnswerField(f"Edge length of cube {index} along X.", AnswerUnit.LENGTH)
               for index in range(1, len(self.object_names) + 1)},
            "line_y_env_m": AnswerField("White line Y coordinate in the environment frame.", AnswerUnit.LENGTH),
        }

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {"positions_env_m": ObjectPositions(self.object_names)}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return torch.zeros(observation["positions_env_m"].shape[0], dtype=torch.bool,
                           device=observation["positions_env_m"].device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0, metrics={"report_coverage": 0.0},
                                failure_reason="No edge lengths and line position submitted")

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        fields = self.answer_fields()
        if set(answers) != set(fields) or any(not math.isfinite(value) for value in answers.values()):
            raise ValueError("Submit one finite estimate for each cube edge and the line Y coordinate")
        ordered_sizes_m = sorted(zip(self.object_names, self.sizes_m, strict=True),
                                 key=lambda item: layout.assets[item[0]].position_m[:2])
        truths_m = (*(size_m[0] for _, size_m in ordered_sizes_m), layout.parameters["line_y_env_m"])
        metrics = {"report_coverage": 1.0}
        errors_m = []
        for field, truth_m in zip(fields, truths_m, strict=True):
            name = field.removesuffix("_m")
            error_m = abs(answers[field] - truth_m)
            errors_m.append(error_m)
            metrics.update({
                f"{name}_estimated_m": answers[field], f"{name}_true_m": truth_m,
                f"{name}_absolute_error_m": error_m,
            })
        correct_count = sum(error_m <= self.tolerance_m + 1e-12 for error_m in errors_m)
        success = correct_count == len(fields)
        metrics.update({
            "mean_absolute_error_m": sum(errors_m) / len(fields),
            "within_tolerance_count": float(correct_count),
        })
        return EvaluationResult(success=success, progress=correct_count / len(fields), metrics=metrics,
                                failure_reason=None if success else "Estimates exceed the absolute error tolerance")


def initial_gap_m(layout: TaskLayout, names: tuple[str, ...], sizes_m: tuple[tuple[float, float, float], ...]) -> float:
    return abs(layout.assets[names[1]].position_m[0] - layout.assets[names[0]].position_m[0]) - (sizes_m[0][0] + sizes_m[1][0]) / 2


class SurfaceGapPlacementTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        orientations_env_xyzw = observation["orientations_env_xyzw"]
        norms = orientations_env_xyzw.norm(dim=-1)
        unit = orientations_env_xyzw / norms.unsqueeze(-1).clamp_min(1e-8)
        up_dot = 1 - 2 * (unit[:, 0].square() + unit[:, 1].square())
        upright = (norms > 1e-8) & orientations_env_xyzw.isfinite().all(-1) & (up_dot >= math.cos(math.radians(5)))
        return {name: {"upright": bool(passed)} for name, passed
                in zip(self.goal.object_names, upright, strict=True)}

    config: SurfaceGapPlacementTaskConfig
    objects: RigidObjects

    def __init__(self, config: SurfaceGapPlacementTaskConfig, objects: RigidObjects) -> None:
        names = tuple(objects.assets)
        sizes_m = tuple(objects.sizes_m.values())
        if len(names) != 2 or any(asset.kinematic for asset in objects.assets.values()):
            raise ValueError("Surface-gap placement requires exactly two dynamic cuboids")
        if sum(size[0] for size in sizes_m) + max(config.target_gap_range_cm[1] / 100, config.initial_gap_range_m[1]) >= config.line_length_m:
            raise ValueError("Both cuboids and all configured gaps must fit along the line")
        if config.ruler_offset_m <= max(size[1] for size in sizes_m) / 2:
            raise ValueError("Ruler must sit outside the cuboid footprints")
        row_clearance_m = max(size[1] for size in sizes_m) + config.lateral_tolerance_m + config.layout.minimum_object_gap_m
        if not (config.pair_center_y_range_env_m[1] + row_clearance_m <= config.line_y_range_env_m[0]
                or config.pair_center_y_range_env_m[0] - row_clearance_m >= config.line_y_range_env_m[1]):
            raise ValueError("Initial Y range must keep the cuboids clear of the destination row")
        for name, size_m in zip(names, sizes_m, strict=True):
            mesh = objects.collision_mesh(name)
            vertices_object_m = torch.as_tensor(mesh.vertices_m, dtype=torch.float64)
            half_size_m = vertices_object_m.new_tensor(size_m) / 2
            triangles_object_m = vertices_object_m[torch.as_tensor(mesh.faces)]
            planar_faces = ((triangles_object_m.amax(1) - triangles_object_m.amin(1)) < 1e-7).any(-1).all()
            if not (torch.allclose(vertices_object_m.abs(), half_size_m.expand_as(vertices_object_m), atol=1e-7, rtol=0)
                    and torch.unique(vertices_object_m, dim=0).shape[0] == 8 and planar_faces):
                raise ValueError(f"{name} must be a centred solid cuboid matching its size metadata")
        goal = (SurfaceGapGeometryGoal(names, sizes_m, config.qa.absolute_error_tolerance_m)
                if config.evaluation.mode == EvaluationMode.QA else SurfaceGapGoal(names, sizes_m, config))
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        target_gap_m = rng.randint(*self.config.target_gap_range_cm) / 100
        names = list(self.assets)
        rng.shuffle(names)
        for _ in range(self.config.layout.layout_sampling_attempts):
            gap_m = rng.uniform(*self.config.initial_gap_range_m)
            if abs(gap_m - target_gap_m) < self.config.initial_gap_difference_m:
                continue
            gap_center_x_env_m = rng.uniform(*self.config.pair_center_x_range_env_m)
            pair_center_y_env_m = rng.uniform(*self.config.pair_center_y_range_env_m)
            assets = {}
            for side, name in zip((-1, 1), names, strict=True):
                size_m = self.metadata[name].size
                assets[name] = AssetPlacement(
                    position_m=(gap_center_x_env_m + side*(gap_m + size_m[0])/2,
                                pair_center_y_env_m,
                                context.table_top_z_m + size_m[2]/2 + self.config.layout.spawn_clearance_m),
                    orientation_xyzw=(0, 0, 0, 1),
                )
            layout = TaskLayout(task_id=self.task_id, seed=seed, assets=assets, parameters={
                "target_gap_m": target_gap_m, "line_y_env_m": rng.uniform(*self.config.line_y_range_env_m),
            })
            try:
                self.validate_layout(context, layout)
            except ValueError:
                continue
            return layout
        raise RuntimeError(f"Could not sample a surface-gap layout for seed {seed}")

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state or set(layout.parameters) != set(PARAMETERS):
            raise ValueError("Surface-gap layouts require target_gap_m and line_y_env_m")
        if not self.config.line_y_range_env_m[0] <= layout.parameters["line_y_env_m"] <= self.config.line_y_range_env_m[1]:
            raise ValueError("Guide line lies outside its configured Y range")
        target_cm = layout.parameters["target_gap_m"] * 100
        if not (self.config.target_gap_range_cm[0] - 1e-8 <= target_cm <= self.config.target_gap_range_cm[1] + 1e-8
                and math.isclose(target_cm, round(target_cm), abs_tol=1e-8)):
            raise ValueError("Target gap must be a configured integer number of centimetres")
        pair_center_y_env_m = next(iter(layout.assets.values())).position_m[1]
        if not self.config.pair_center_y_range_env_m[0] <= pair_center_y_env_m <= self.config.pair_center_y_range_env_m[1]:
            raise ValueError("Initial cuboids must lie in the configured source Y range")
        for placement in layout.assets.values():
            if placement.orientation_xyzw != (0, 0, 0, 1) or not math.isclose(
                placement.position_m[1], pair_center_y_env_m, abs_tol=1e-8,
            ):
                raise ValueError("Initial cuboids must be aligned with X and share the same source Y")
        gap_m = initial_gap_m(layout, tuple(self.assets), tuple(self.objects.sizes_m.values()))
        if not self.config.initial_gap_range_m[0] - 1e-9 <= gap_m <= self.config.initial_gap_range_m[1] + 1e-9:
            raise ValueError("Initial gap lies outside its configured range")
        if abs(gap_m - layout.parameters["target_gap_m"]) < self.config.initial_gap_difference_m:
            raise ValueError("Initial gap is too close to the target")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        line_x_env_m, line_y_env_m = self.config.line_x_env_m, layout.parameters["line_y_env_m"]
        line_start_env_m = line_x_env_m - self.config.line_length_m / 2
        line_end_env_m = line_x_env_m + self.config.line_length_m / 2
        if not context.x_range_m[0] <= line_start_env_m < line_end_env_m <= context.x_range_m[1]:
            raise ValueError("Guide line must fit inside the placement area")
        if line_y_env_m - self.config.ruler_offset_m - 0.05 < context.y_range_m[0]:
            raise ValueError("Ruler and labels must fit inside the placement area")
        target_half_width_m = max(size[1] for size in self.objects.sizes_m.values()) / 2 + self.config.lateral_tolerance_m
        if not context.y_range_m[0] <= line_y_env_m - target_half_width_m < line_y_env_m + target_half_width_m <= context.y_range_m[1]:
            raise ValueError("Destination row must fit inside the placement area")
        for name, placement in layout.assets.items():
            size_m = self.metadata[name].size
            x_env_m, y_env_m, z_env_m = placement.position_m
            if not (line_start_env_m <= x_env_m - size_m[0]/2 < x_env_m + size_m[0]/2 <= line_end_env_m
                    and context.y_range_m[0] <= y_env_m - size_m[1]/2 < y_env_m + size_m[1]/2 <= context.y_range_m[1]):
                raise ValueError("Initial footprints must fit within the line's X span and the placement area")
            expected_z_env_m = context.table_top_z_m + size_m[2]/2 + self.config.layout.spawn_clearance_m
            if not math.isclose(z_env_m, expected_z_env_m, abs_tol=1e-9):
                raise ValueError("Cuboid must start at tabletop height plus spawn clearance")
        if initial_gap_m(layout, tuple(self.assets), tuple(self.objects.sizes_m.values())) < self.config.layout.minimum_object_gap_m:
            raise ValueError("Initial surface gap violates minimum_object_gap_m")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            target_gap_cm=AnswerUnit.LENGTH.format(layout.parameters['target_gap_m']),
            tolerance_cm=AnswerUnit.LENGTH.format(self.config.gap_tolerance_m),
            line_tolerance_cm=AnswerUnit.LENGTH.format(self.config.lateral_tolerance_m),
            qa_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa.absolute_error_tolerance_m),
        )

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        x_env_m, y_env_m = self.config.line_x_env_m, layout.parameters["line_y_env_m"]
        z_env_m = context.table_top_z_m + 0.0003
        identity = (0, 0, 0, 1)
        line = VisualCuboid((x_env_m, y_env_m, z_env_m), (self.config.line_length_m, 0.003, 0.0003), identity, (1, 1, 1))
        ruler = []
        if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED:
            ruler_y_env_m = y_env_m - self.config.ruler_offset_m
            ruler.append(VisualCuboid((x_env_m, ruler_y_env_m - 0.022, z_env_m),
                                     (self.config.line_length_m + 0.024, 0.065, 0.0003), identity, (1, 1, 1)))
            z_env_m += 0.0004
            black = (0.02, 0.02, 0.02)
            ruler.append(VisualCuboid((x_env_m, ruler_y_env_m, z_env_m), (self.config.line_length_m, 0.0015, 0.0004), identity, black))
            count = round(self.config.line_length_m / self.config.measurement_tick_spacing_m)
            for index in range(count + 1):
                tick_x_env_m = x_env_m - self.config.line_length_m / 2 + index*self.config.measurement_tick_spacing_m
                major = index % self.config.measurement_label_every == 0
                tick_length_m = 0.016 if major else 0.008
                ruler.append(VisualCuboid((tick_x_env_m, ruler_y_env_m - tick_length_m/2, z_env_m),
                                         (0.001, tick_length_m, 0.0004), identity, black))
                if major:
                    ruler.extend(_measurement_label(f"{index*self.config.measurement_tick_spacing_m*100:g}",
                                                    (tick_x_env_m, ruler_y_env_m - 0.032, z_env_m)))
            ruler.extend(_measurement_label("cm", (x_env_m + self.config.line_length_m / 2 + 0.035,
                                                  ruler_y_env_m - 0.032, z_env_m)))
        return TaskVisuals(cuboids=(line,), assistance_cuboids=tuple(ruler))

    def expert(self, scene: SceneConfig, layout: TaskLayout) -> Iterator[SkillRequest]:
        if self.config.evaluation.mode == EvaluationMode.QA:
            raise ValueError("QA requires an answer submission")
        names = sorted(self.assets, key=lambda name: layout.assets[name].position_m[0])
        approach_m = scene.manipulation.place_approach_distance_m
        for side, name in zip((-1, 1), names, strict=True):
            size_m = self.metadata[name].size
            target_pose_env = Pose((
                self.config.line_x_env_m + side*(layout.parameters["target_gap_m"] + size_m[0])/2,
                layout.parameters["line_y_env_m"],
                scene.table.position_m[2] + scene.table.size_m[2]/2 + size_m[2]/2 + self.config.layout.spawn_clearance_m,
            ), (0, 0, 0, 1))
            yield Pick(name, "auto", target_object_pose_env=target_pose_env, target_approach_distance_m=approach_m)
            yield Transport(name, "auto", Pose(offset_z_env(target_pose_env.position_m, approach_m), target_pose_env.orientation_xyzw))
            yield Place(name, "auto", target_pose_env)
            yield Zero("auto")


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
