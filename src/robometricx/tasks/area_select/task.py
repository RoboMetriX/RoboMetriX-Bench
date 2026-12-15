"""Select tableware by its outer silhouette area."""

import json
import math
import random
from pathlib import Path

from robometricx.config.base import FrozenModel, Name, Position2, PositiveFloat, PositiveInt, UnitIntervalFloat
from robometricx.tasks.common.answers import AnswerUnit
from robometricx.skills.geometry import quaternion_xyzw_from_rpy
from robometricx.tasks.common.evaluation import EvaluationResult, EvaluatorObservation
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import (
    PlacementContext, generate_tabletop_layout, validate_tabletop_layout,
)
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid

from .scoring import AreaEstimationGoal, AreaSelectGoal


class AreaSelectQAConfig(FrozenModel):
    absolute_error_tolerance_m2: PositiveFloat


class AreaSelectTaskConfig(TaskConfig):
    qa: AreaSelectQAConfig
    supports: dict[Name, Name]
    region_position_env_xy_m: Position2
    region_size_m: tuple[PositiveFloat, PositiveFloat]
    region_color_rgb: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    source_x_range_env_m: Position2
    measurement_axis_margin_m: PositiveFloat
    measurement_tick_spacing_m: PositiveFloat
    measurement_label_every: PositiveInt


class AreaSelectTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        return self.goal.target_constraint(observation, observation["target_area_m2"], self.goal.object_areas_m2)

    config: AreaSelectTaskConfig
    objects: RigidObjects
    goal: AreaSelectGoal | AreaEstimationGoal

    def __init__(self, config: AreaSelectTaskConfig, objects: RigidObjects) -> None:
        names = tuple(name for name, asset in objects.assets.items() if not asset.kinematic)
        areas_m2 = tuple(
            json.loads(Path(asset.metadata_path).read_text())["geometry"]["outline_area_m2"]
            * asset.scale[0] * asset.scale[1]
            for asset in objects.assets.values() if not asset.kinematic
        )
        if any(not math.isfinite(area_m2) or area_m2 <= 0 for area_m2 in areas_m2):
            raise ValueError("Candidates must have positive finite areas")
        if len(areas_m2) < 2 or any(math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
                                  for index, a in enumerate(areas_m2) for b in areas_m2[index + 1:]):
            raise ValueError("Candidates must have at least two distinct areas")
        if any(math.hypot(*objects.metadata[name].size[:2]) > min(config.region_size_m) for name in names):
            raise ValueError("The placement region must contain each candidate at any yaw")
        if config.evaluation.mode == EvaluationMode.QA:
            goal = AreaEstimationGoal(names, areas_m2, config.qa.absolute_error_tolerance_m2)
        else:
            goal = AreaSelectGoal(
                object_names=names, object_areas_m2=areas_m2,
                collision_meshes_object=tuple(objects.collision_mesh(name) for name in names),
                region_position_env_xy_m=config.region_position_env_xy_m, region_size_m=config.region_size_m,
            )
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)
        if set(config.supports) != set(self.goal.object_names):
            raise ValueError("Every candidate requires one support")
        fixtures = {name for name, asset in self.assets.items() if asset.kinematic}
        if set(config.supports.values()) != fixtures or len(fixtures) != len(config.supports):
            raise ValueError("Each candidate must have a distinct kinematic support")
        height_m = self.metadata[next(iter(config.supports.values()))].size[2]
        for candidate, support in config.supports.items():
            size_m = self.metadata[support].size
            if not math.isclose(size_m[2], height_m, abs_tol=1e-9):
                raise ValueError("Candidate supports must have equal heights")
            if math.hypot(*size_m[:2]) >= min(self.metadata[candidate].size[:2]):
                raise ValueError("Supports must fit beneath the centre of each candidate")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(
            target_area_cm2=AnswerUnit.AREA.format(layout.parameters['target_area_m2']),
            qa_tolerance_cm2=AnswerUnit.AREA.format(self.config.qa.absolute_error_tolerance_m2),
        )

    def _region_placement(self, context: PlacementContext) -> AssetPlacement:
        return AssetPlacement(position_m=(*self.config.region_position_env_xy_m, context.table_top_z_m),
                              orientation_xyzw=(0.0, 0.0, 0.0, 1.0))

    def _source_context(self, context: PlacementContext) -> PlacementContext:
        return context.model_copy(update={"x_range_m": (
            max(context.x_range_m[0], self.config.source_x_range_env_m[0]),
            min(context.x_range_m[1], self.config.source_x_range_env_m[1]),
        )})

    def _candidate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        source = generate_tabletop_layout(
            task_id=self.task_id, context=self._source_context(context),
            asset_sizes_m={**{name: self.metadata[name].size for name in self.goal.object_names},
                           "placement_region": (*self.config.region_size_m, 0.0002)},
            fixed_asset_placements={"placement_region": self._region_placement(context)},
            seed=seed, **self.config.layout.model_dump(),
        )
        return TaskLayout(task_id=self.task_id, seed=seed,
                          assets={name: source.assets[name] for name in self.goal.object_names},
                          parameters={"target_area_m2": random.Random(seed).choice(self.goal.object_areas_m2)})

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state or set(layout.parameters) != {"target_area_m2"}:
            raise ValueError("Area selection layouts require only target_area_m2")
        if not any(math.isclose(layout.parameters["target_area_m2"], area_m2, rel_tol=0, abs_tol=1e-9)
                   for area_m2 in self.goal.object_areas_m2):
            raise ValueError("Target area must match a candidate")

    def _candidate_context(self, context: PlacementContext) -> PlacementContext:
        support = next(iter(self.config.supports.values()))
        x_env_m, y_env_m, z_env_m = context.table.position_m
        table = context.table.model_copy(update={
            "position_m": (x_env_m, y_env_m, z_env_m + self.metadata[support].size[2]),
        })
        return context.model_copy(update={"table": table})

    def _support_placement(
        self, context: PlacementContext, candidate: AssetPlacement, support: str,
    ) -> AssetPlacement:
        return AssetPlacement(
            position_m=(*candidate.position_m[:2], context.table_top_z_m + self.metadata[support].size[2] / 2),
            orientation_xyzw=(0, 0, 0, 1),
        )

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        layout = self._candidate_layout(self._candidate_context(context), seed)
        assets = {
            **layout.assets,
            **{support: self._support_placement(context, layout.assets[candidate], support)
               for candidate, support in self.config.supports.items()},
        }
        layout = layout.model_copy(update={"assets": assets})
        self.validate_layout(context, layout)
        return layout

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        candidate_context = self._candidate_context(context)
        region = self._region_placement(candidate_context)
        for axis, bounds in enumerate((candidate_context.x_range_m, candidate_context.y_range_m)):
            center_m = region.position_m[axis]
            if not bounds[0] <= center_m - self.config.region_size_m[axis] / 2 < center_m + self.config.region_size_m[axis] / 2 <= bounds[1]:
                raise ValueError("Placement region must fit in the placement area")
        candidates = {name: layout.assets[name] for name in self.goal.object_names}
        validate_tabletop_layout(task_id=self.task_id, context=self._source_context(candidate_context),
                                layout=layout.model_copy(update={"assets": candidates}),
                                asset_sizes_m={name: self.metadata[name].size for name in candidates},
                                spawn_clearance_m=self.config.layout.spawn_clearance_m,
                                minimum_object_gap_m=self.config.layout.minimum_object_gap_m)
        radius_m = math.hypot(*self.config.region_size_m) / 2
        for name, placement in candidates.items():
            required_m = radius_m + math.hypot(*self.metadata[name].size[:2]) / 2 + self.config.layout.minimum_object_gap_m
            if math.dist(placement.position_m[:2], region.position_m[:2]) + 1e-9 < required_m:
                raise ValueError("Candidates must start outside the placement region with the configured gap")
        for candidate, support in self.config.supports.items():
            if layout.assets[support] != self._support_placement(context, layout.assets[candidate], support):
                raise ValueError("Each support must be centred below its candidate on the tabletop")

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        region = VisualCuboid((*self.config.region_position_env_xy_m, context.table_top_z_m + 0.0002),
                              (*self.config.region_size_m, 0.0002), (0, 0, 0, 1), self.config.region_color_rgb)
        axes = self._measurement_axes(context) if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED else ()
        return TaskVisuals(cuboids=(region,), assistance_cuboids=axes)

    def _measurement_axes(self, context: PlacementContext) -> tuple[VisualCuboid, ...]:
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
