"""Select cuboids by volume or estimate every candidate's volume."""

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from robometricx.config.base import FrozenModel, Position2, PositiveFloat, PositiveInt, UnitIntervalFloat
from robometricx.skills.geometry import quaternion_xyzw_from_rpy
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectOrientations, ObjectPositions, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import (
    PlacementContext, generate_tabletop_layout, validate_tabletop_layout,
)
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.selection_region import SelectionRegion
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid


@dataclass(frozen=True, slots=True)
class VolumeSelectGoal(SelectionRegion):
    object_volumes_m3: tuple[float, ...]

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions_env_m": ObjectPositions(self.object_names),
            "orientations_env_xyzw": ObjectOrientations(self.object_names),
            "target_volume_m3": LayoutParameters(("target_volume_m3",), dtype=torch.float64),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        region = self.measure_region(observation, observation["target_volume_m3"], self.object_volumes_m3)
        return {
            "success": region.valid & region.target_inside & (region.wrong_object_count == 0),
            "inside": region.inside,
            "volume_errors_m3": region.property_errors,
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not value.isfinite().all() for value in observation.values()):
            return EvaluationResult(success=False, progress=0.0, failure_reason="Non-finite object observation")
        values = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        success = bool(values["success"][0])
        selected = values["inside"][0].nonzero().flatten()
        metrics = ({"volume_error_m3": float(values["volume_errors_m3"][0, selected.item()])}
                   if selected.numel() == 1 else {})
        return EvaluationResult(
            success=success, progress=float(success),
            metrics=metrics,
            failure_reason=None if success else "Target containment or distractor exclusion is not satisfied",
        )


@dataclass(frozen=True, slots=True)
class VolumeEstimationGoal:
    object_names: tuple[str, ...]
    object_volumes_m3: tuple[float, ...]
    absolute_error_tolerance_m3: float

    def answer_fields(self) -> tuple[str, ...]:
        return tuple(f"item_{index + 1}" for index in range(len(self.object_names)))

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            field: AnswerField(f"Volume of item {index}.", AnswerUnit.VOLUME)
            for index, field in enumerate(self.answer_fields(), start=1)
        }

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {"positions_env_m": ObjectPositions(self.object_names)}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return torch.zeros(observation["positions_env_m"].shape[0], dtype=torch.bool,
                           device=observation["positions_env_m"].device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0, metrics={"report_coverage": 0.0},
                                failure_reason="No volume estimates submitted")

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        fields = self.answer_fields()
        if set(answers) != set(fields):
            raise ValueError("Submit exactly one volume estimate for each candidate")
        ordered = sorted(zip(self.object_names, self.object_volumes_m3, strict=True),
                         key=lambda item: layout.assets[item[0]].position_m[:2])
        metrics = {"report_coverage": 1.0}
        errors_m3 = []
        scores = []
        for field, (_, volume_m3) in zip(fields, ordered, strict=True):
            estimate_m3 = answers[field]
            if not math.isfinite(estimate_m3):
                raise ValueError("Volume estimates must be finite")
            error_m3 = abs(estimate_m3 - volume_m3)
            errors_m3.append(error_m3)
            scores.append(100 * max(0.0, 1 - error_m3 / self.absolute_error_tolerance_m3))
            metrics.update({
                f"{field}_estimated_volume_m3": estimate_m3,
                f"{field}_true_volume_m3": volume_m3,
                f"{field}_absolute_error_m3": error_m3,
            })
        success = all(error_m3 <= self.absolute_error_tolerance_m3 + 1e-12 for error_m3 in errors_m3)
        score = sum(scores) / len(fields)
        metrics.update({"mean_absolute_error_m3": sum(errors_m3) / len(fields)})
        return EvaluationResult(success=success, progress=score / 100, metrics=metrics,
                                failure_reason=None if success else "Estimates exceed the absolute error tolerance")


class VolumeSelectQAConfig(FrozenModel):
    absolute_error_tolerance_m3: PositiveFloat


class VolumeSelectTaskConfig(TaskConfig):
    qa: VolumeSelectQAConfig
    region_position_env_xy_m: Position2
    region_size_m: tuple[PositiveFloat, PositiveFloat]
    region_color_rgb: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    source_x_range_env_m: Position2
    measurement_axis_margin_m: PositiveFloat
    measurement_tick_spacing_m: PositiveFloat
    measurement_label_every: PositiveInt


class VolumeSelectTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        return self.goal.target_constraint(observation, observation["target_volume_m3"], self.goal.object_volumes_m3)

    config: VolumeSelectTaskConfig
    objects: RigidObjects
    goal: VolumeSelectGoal | VolumeEstimationGoal

    def __init__(self, config: VolumeSelectTaskConfig, objects: RigidObjects) -> None:
        names = tuple(objects.assets)
        volumes_m3 = tuple(math.prod(metadata.size) for metadata in objects.metadata.values())
        if any(asset.kinematic for asset in objects.assets.values()) or any(
            not math.isfinite(value) or value <= 0 for value in volumes_m3
        ):
            raise ValueError("Candidates must be dynamic with positive finite volumes")
        if len(volumes_m3) < 2 or any(math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
                                    for index, a in enumerate(volumes_m3) for b in volumes_m3[index + 1:]):
            raise ValueError("Candidates must have at least two distinct volumes")
        if any(math.hypot(*objects.metadata[name].size[:2]) > min(config.region_size_m) for name in names):
            raise ValueError("The placement region must contain each candidate at any yaw")
        if config.evaluation.mode == EvaluationMode.QA:
            goal = VolumeEstimationGoal(names, volumes_m3, config.qa.absolute_error_tolerance_m3)
        else:
            goal = VolumeSelectGoal(
                object_names=names, object_volumes_m3=volumes_m3,
                collision_meshes_object=tuple(objects.collision_mesh(name) for name in names),
                region_position_env_xy_m=config.region_position_env_xy_m, region_size_m=config.region_size_m,
            )
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)

    def _region_placement(self, context: PlacementContext) -> AssetPlacement:
        return AssetPlacement(position_m=(*self.config.region_position_env_xy_m, context.table_top_z_m),
                              orientation_xyzw=(0.0, 0.0, 0.0, 1.0))

    def _source_context(self, context: PlacementContext) -> PlacementContext:
        return context.model_copy(update={"x_range_m": (
            max(context.x_range_m[0], self.config.source_x_range_env_m[0]),
            min(context.x_range_m[1], self.config.source_x_range_env_m[1]),
        )})

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        source = generate_tabletop_layout(
            task_id=self.task_id, context=self._source_context(context),
            asset_sizes_m={**{name: self.metadata[name].size for name in self.goal.object_names},
                           "placement_region": (*self.config.region_size_m, 0.0002)},
            fixed_asset_placements={"placement_region": self._region_placement(context)},
            seed=seed, **self.config.layout.model_dump(),
        )
        layout = TaskLayout(task_id=self.task_id, seed=seed,
                            assets={name: source.assets[name] for name in self.goal.object_names},
                            parameters={"target_volume_m3": random.Random(seed).choice(self.goal.object_volumes_m3)})
        self.validate_layout(context, layout)
        return layout

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state or set(layout.parameters) != {"target_volume_m3"}:
            raise ValueError("Volume selection layouts require only target_volume_m3")
        if not any(math.isclose(layout.parameters["target_volume_m3"], value, rel_tol=0, abs_tol=1e-9)
                   for value in self.goal.object_volumes_m3):
            raise ValueError("Target volume must match a candidate")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        region = self._region_placement(context)
        for axis, bounds in enumerate((context.x_range_m, context.y_range_m)):
            center_m = region.position_m[axis]
            if not bounds[0] <= center_m - self.config.region_size_m[axis] / 2 < center_m + self.config.region_size_m[axis] / 2 <= bounds[1]:
                raise ValueError("Placement region must fit in the placement area")
        validate_tabletop_layout(task_id=self.task_id, context=self._source_context(context), layout=layout,
                                asset_sizes_m={name: self.metadata[name].size for name in self.goal.object_names},
                                spawn_clearance_m=self.config.layout.spawn_clearance_m,
                                minimum_object_gap_m=self.config.layout.minimum_object_gap_m)
        radius_m = math.hypot(*self.config.region_size_m) / 2
        for name, placement in layout.assets.items():
            required_m = radius_m + math.hypot(*self.metadata[name].size[:2]) / 2 + self.config.layout.minimum_object_gap_m
            if math.dist(placement.position_m[:2], region.position_m[:2]) + 1e-9 < required_m:
                raise ValueError("Candidates must start outside the placement region with the configured gap")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            target_volume_cm3=AnswerUnit.VOLUME.format(layout.parameters['target_volume_m3']),
            qa_tolerance_cm3=AnswerUnit.VOLUME.format(self.config.qa.absolute_error_tolerance_m3),
        )

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        region = VisualCuboid((*self.config.region_position_env_xy_m, context.table_top_z_m + 0.0002),
                              (*self.config.region_size_m, 0.0002), (0, 0, 0, 1), self.config.region_color_rgb)
        axes = self._measurement_axes(context) if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED else ()
        return TaskVisuals(cuboids=(region,), assistance_cuboids=axes)

    def _planar_measurement_axes(self, context: PlacementContext) -> tuple[VisualCuboid, ...]:
        source = self._source_context(context)
        margin_m = self.config.measurement_axis_margin_m
        origin_env_xy_m = (source.x_range_m[0] - margin_m, source.y_range_m[0] - margin_m)
        spans_m = (source.x_range_m[1] - source.x_range_m[0] + 2 * margin_m,
                   source.y_range_m[1] - source.y_range_m[0] + 2 * margin_m)
        tick_m = self.config.measurement_tick_spacing_m
        label_every = self.config.measurement_label_every
        z_env_m = context.table_top_z_m + 0.0006
        black = (0.02, 0.02, 0.02)
        identity = (0, 0, 0, 1)
        cuboids = []
        for axis, span_m in enumerate(spans_m):
            count = math.ceil(span_m / tick_m)
            length_m = count * tick_m
            center_env_m = [*origin_env_xy_m, z_env_m]
            center_env_m[axis] += length_m / 2
            size_m = (length_m, 0.002, 0.0004) if axis == 0 else (0.002, length_m, 0.0004)
            cuboids.append(VisualCuboid(tuple(center_env_m), size_m, identity, black))
            for index in range(count + 1):
                position_env_m = [*origin_env_xy_m, z_env_m]
                position_env_m[axis] += index * tick_m
                major = index % label_every == 0
                tick_length_m = 0.018 if major else 0.008
                position_env_m[1 - axis] -= tick_length_m / 2
                size_m = ((0.0015, tick_length_m, 0.0004) if axis == 0
                          else (tick_length_m, 0.0015, 0.0004))
                cuboids.append(VisualCuboid(tuple(position_env_m), size_m, identity, black))
                if major:
                    position_env_m[1 - axis] = origin_env_xy_m[1 - axis] - 0.035
                    cuboids.extend(_measurement_label(f"{index * tick_m * 100:g}", tuple(position_env_m)))
            unit_position_env_m = [*origin_env_xy_m, z_env_m]
            unit_position_env_m[axis] += length_m / 2
            unit_position_env_m[1 - axis] -= 0.065
            cuboids.extend(_measurement_label("cm", tuple(unit_position_env_m)))
            end_env_m = [*origin_env_xy_m, z_env_m]
            end_env_m[axis] += length_m
            for side in (-1, 1):
                angle = axis * math.pi / 2 + side * math.pi / 4
                center_env_m = (end_env_m[0] - 0.008 * math.cos(angle),
                                end_env_m[1] - 0.008 * math.sin(angle), z_env_m)
                cuboids.append(VisualCuboid(center_env_m, (0.023, 0.002, 0.0004),
                                           quaternion_xyzw_from_rpy(0, 0, angle), black))
            end_env_m[axis] += 0.028
            strokes = (((0, 0, math.pi / 4, 0.022), (0, 0, -math.pi / 4, 0.022)) if axis == 0
                       else ((-0.004, 0.004, -math.pi / 4, 0.012),
                             (0.004, 0.004, math.pi / 4, 0.012), (0, -0.006, math.pi / 2, 0.012)))
            for dx_m, dy_m, angle, length_m in strokes:
                center_env_m = (end_env_m[0] + dx_m, end_env_m[1] + dy_m, z_env_m)
                cuboids.append(VisualCuboid(center_env_m, (length_m, 0.002, 0.0004),
                                           quaternion_xyzw_from_rpy(0, 0, angle), black))
        return tuple(cuboids)

    def _measurement_axes(self, context: PlacementContext) -> tuple[VisualCuboid, ...]:
        source = self._source_context(context)
        margin_m = self.config.measurement_axis_margin_m
        origin_env_m = (sum(source.x_range_m) / 2, source.y_range_m[0] - margin_m,
                        context.table_top_z_m)
        tick_m = self.config.measurement_tick_spacing_m
        label_every = self.config.measurement_label_every
        maximum_height_m = max(size[2] for size in self.objects.sizes_m.values())
        count = math.ceil((maximum_height_m + margin_m) / (tick_m * label_every)) * label_every
        length_m = count * tick_m
        x_env_m, y_env_m, z_env_m = origin_env_m
        black = (0.02, 0.02, 0.02)
        identity = (0, 0, 0, 1)
        cuboids = [VisualCuboid((x_env_m, y_env_m, z_env_m + length_m / 2),
                               (0.002, 0.002, length_m), identity, black)]
        for index in range(count + 1):
            height_m = index * tick_m
            major = index % label_every == 0
            tick_length_m = 0.018 if major else 0.008
            cuboids.append(VisualCuboid((x_env_m - tick_length_m / 2, y_env_m, z_env_m + height_m),
                                       (tick_length_m, 0.0015, 0.0015), identity, black))
            if major:
                for digit in _measurement_label(f"{height_m * 100:g}", (0, 0, 0)):
                    dx_m, dy_m, _ = digit.position_env_m
                    width_m, height_m_digit, depth_m = digit.size_m
                    cuboids.append(VisualCuboid((x_env_m - 0.035 + dx_m, y_env_m, z_env_m + height_m + dy_m),
                                               (width_m, height_m_digit, depth_m),
                                               quaternion_xyzw_from_rpy(math.pi / 2, 0, 0), black))
        for label in _measurement_label("cm", (0, 0, 0)):
            dx_m, dy_m, _ = label.position_env_m
            cuboids.append(VisualCuboid((x_env_m - 0.045 + dx_m, y_env_m, z_env_m + length_m + 0.028 + dy_m),
                                       label.size_m, quaternion_xyzw_from_rpy(math.pi / 2, 0, 0), black))
        for angle in (-math.pi / 4, math.pi / 4):
            cuboids.append(VisualCuboid((x_env_m + 0.008 * math.sin(angle), y_env_m,
                                        z_env_m + length_m - 0.008 * math.cos(angle)),
                                       (0.002, 0.002, 0.023),
                                       quaternion_xyzw_from_rpy(0, angle, 0), black))
        for dz_m, angle, stroke_length_m in ((0.008, 0.0, 0.018), (-0.008, 0.0, 0.018),
                                           (0.0, -math.pi / 4, 0.022)):
            cuboids.append(VisualCuboid((x_env_m, y_env_m, z_env_m + length_m + 0.028 + dz_m),
                                       (stroke_length_m, 0.002, 0.002),
                                       quaternion_xyzw_from_rpy(0, angle, 0), black))
        return (*self._planar_measurement_axes(context), *cuboids)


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
