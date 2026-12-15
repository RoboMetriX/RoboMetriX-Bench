"""Place three interchangeable objects at equally spaced polar targets."""

import itertools
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import torch
from pydantic import Field, model_validator
from torch import Tensor

from robometricx.config.base import FiniteFloat, FrozenModel, Position2, PositiveFloat
from robometricx.skills.geometry import quaternion_xyzw_from_rpy
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectPositions, ObjectOrientations, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.protractor import protractor_meshes
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationTermCfg


def _qa_positions(env: 'ManagerBasedEnv', object_names: tuple[str, ...]) -> Tensor:
    if env.num_envs != 1 or torch.count_nonzero(env.scene.env_origins).item():
        raise ValueError('World-coordinate QA requires one environment at the world origin')
    return torch.stack([env.scene[name].data.root_pos_w.torch for name in object_names], dim=1)


class CenterQaConfig(FrozenModel):
    position_tolerance_m: PositiveFloat


class CircularPlacementTaskConfig(TaskConfig):
    qa: CenterQaConfig
    center_x_range_env_m: Position2
    center_y_range_env_m: Position2
    source_x_range_env_m: Position2
    source_y_range_env_m: Position2
    radius_values_m: tuple[PositiveFloat, ...] = Field(min_length=1)
    start_angle_values_deg: tuple[FiniteFloat, ...] = Field(min_length=1)
    position_tolerance_m: PositiveFloat

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        for bounds in (self.center_x_range_env_m, self.center_y_range_env_m,
                       self.source_x_range_env_m, self.source_y_range_env_m):
            if bounds[0] > bounds[1]:
                raise ValueError("placement ranges must be ordered")
        for values in (self.radius_values_m, self.start_angle_values_deg):
            if len(values) != len(set(values)):
                raise ValueError("radius and angle choices must be unique")
        if any(not 0 <= angle < 120 for angle in self.start_angle_values_deg):
            raise ValueError("start angles must be in [0, 120); rotations by 120 degrees are equivalent")
        if 2 * self.position_tolerance_m >= math.sqrt(3) * min(self.radius_values_m):
            raise ValueError("target tolerance regions must not overlap")
        return self


def target_positions_env_xy_m(parameters: dict[str, float]) -> tuple[tuple[float, float], ...]:
    return tuple((
        parameters["center_x_env_m"] + parameters["radius_m"] * math.cos(math.radians(parameters["start_angle_deg"] + 120 * index)),
        parameters["center_y_env_m"] + parameters["radius_m"] * math.sin(math.radians(parameters["start_angle_deg"] + 120 * index)),
    ) for index in range(3))


@dataclass(frozen=True, slots=True)
class CircularPlacementGoal:
    object_names: tuple[str, ...]
    object_size_m: tuple[float, float, float]
    config: CircularPlacementTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions": ObjectPositions(self.object_names),
            "orientations": ObjectOrientations(self.object_names),
            "parameters": LayoutParameters(("center_x_env_m", "center_y_env_m", "radius_m", "start_angle_deg")),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        positions_env_m = observation["positions"]
        parameters = observation["parameters"]
        angles_rad = torch.deg2rad(parameters[:, 3:4] + parameters.new_tensor((0, 120, 240)))
        targets_env_xy_m = parameters[:, None, :2] + parameters[:, 2, None, None] * torch.stack((angles_rad.cos(), angles_rad.sin()), dim=-1)
        permutations = torch.tensor(tuple(itertools.permutations(range(3))), device=positions_env_m.device)
        errors_m = torch.linalg.vector_norm(positions_env_m[:, permutations, :2] - targets_env_xy_m[:, None], dim=-1)
        assignment = errors_m.amax(dim=-1).argmin(dim=-1)
        position_errors_m = errors_m[torch.arange(len(assignment), device=assignment.device), assignment]
        finite = torch.stack([torch.isfinite(observation[name]).flatten(1).all(1) for name in ("positions", "parameters")]).all(0)
        object_success = position_errors_m <= self.config.position_tolerance_m
        metrics = {
            "success": finite & object_success.all(1),
        }
        for index in range(3):
            metrics[f"target_{index}_position_error_m"] = position_errors_m[:, index]
        return metrics

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not torch.isfinite(observation[name]).all() for name in ("positions", "parameters")):
            return EvaluationResult(success=False, progress=0.0, failure_reason="Non-finite observation")
        values = self._measure({key: value.unsqueeze(0) for key, value in observation.items()})
        success = bool(values["success"][0])
        metrics = {key: float(value[0]) for key, value in values.items() if key != "success"}
        return EvaluationResult(success=success, progress=float(success),
            metrics=metrics,
            failure_reason=None if success else "All three objects must occupy distinct polar targets on the table")


@dataclass(frozen=True, slots=True)
class CircleCenterGoal:
    object_names: tuple[str, ...]
    object_size_m: tuple[float, float, float]
    config: CenterQaConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {"positions": ObjectPositions(self.object_names)}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return torch.zeros(observation["positions"].shape[0], device=observation["positions"].device, dtype=torch.bool)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0,
                                failure_reason="No circle center coordinates submitted")

    def answer_fields(self) -> tuple[str, ...]:
        return ("center_x_env_m", "center_y_env_m")

    def answer_schema(self) -> dict[str, AnswerField]:
        return {field: AnswerField(f"Red circle center {axis} coordinate in the environment frame.", AnswerUnit.LENGTH)
                for field, axis in zip(self.answer_fields(), ("X", "Y"), strict=True)}

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()) or any(not math.isfinite(value) for value in answers.values()):
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason="Submit both finite center coordinates")
        error_m = math.hypot(answers["center_x_env_m"] - layout.parameters["center_x_env_m"],
                             answers["center_y_env_m"] - layout.parameters["center_y_env_m"])
        if not math.isfinite(error_m):
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason="Center position error is not finite")
        success = error_m <= self.config.position_tolerance_m
        return EvaluationResult(success=success, progress=float(success),
            metrics={"center_position_error_m": error_m},
            failure_reason=None if success else "Circle center position error exceeds tolerance")


class CircularPlacementTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        orientations_env_xyzw = observation["orientations"]
        norms = orientations_env_xyzw.norm(dim=-1)
        unit = orientations_env_xyzw / norms.unsqueeze(-1).clamp_min(1e-8)
        up_dot = 1 - 2 * (unit[:, 0].square() + unit[:, 1].square())
        upright = (norms > 1e-8) & orientations_env_xyzw.isfinite().all(-1) & (up_dot >= math.cos(math.radians(5)))
        return {name: {"upright": bool(passed)} for name, passed
                in zip(self.goal.object_names, upright, strict=True)}

    config: CircularPlacementTaskConfig
    objects: RigidObjects
    goal: CircularPlacementGoal | CircleCenterGoal

    def build_evaluator_terms(self, context: PlacementContext) -> dict[str, 'ObservationTermCfg']:
        if self.config.evaluation.mode != EvaluationMode.QA:
            return super().build_evaluator_terms(context)
        from isaaclab.managers import ObservationTermCfg
        return {"positions": ObservationTermCfg(func=_qa_positions, params={"object_names": self.goal.object_names})}

    def __init__(self, config: CircularPlacementTaskConfig, objects: RigidObjects) -> None:
        assets = tuple(objects.assets.values())
        if len(assets) != 3 or any(asset.kinematic for asset in assets):
            raise ValueError("circular placement requires three dynamic objects")
        sizes = tuple(objects.metadata[asset.name].size for asset in assets)
        if len({asset.usd_path for asset in assets}) != 1 or len(set(sizes)) != 1:
            raise ValueError("circular placement requires identical assets")
        super().__init__(task_id=config.task,
            config=config, objects=objects,
            goal=(CircleCenterGoal(tuple(objects.assets), sizes[0], config.qa)
                  if config.evaluation.mode == EvaluationMode.QA
                  else CircularPlacementGoal(tuple(objects.assets), sizes[0], config)))

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        for _ in range(self.config.layout.layout_sampling_attempts):
            parameters = {"center_x_env_m": rng.uniform(*self.config.center_x_range_env_m),
                          "center_y_env_m": rng.uniform(*self.config.center_y_range_env_m),
                          "radius_m": rng.choice(self.config.radius_values_m),
                          "start_angle_deg": rng.choice(self.config.start_angle_values_deg)}
            for _ in range(self.config.layout.sampling_attempts_per_object):
                assets = {name: AssetPlacement(position_m=(rng.uniform(*self.config.source_x_range_env_m),
                    rng.uniform(*self.config.source_y_range_env_m), context.table_top_z_m + self.goal.object_size_m[2] / 2 + self.config.layout.spawn_clearance_m),
                    orientation_xyzw=quaternion_xyzw_from_rpy(0, 0, rng.uniform(-math.pi, math.pi))) for name in self.goal.object_names}
                layout = TaskLayout(task_id=self.task_id, seed=seed, assets=assets, parameters=parameters)
                try:
                    self.validate_layout(context, layout)
                except ValueError:
                    continue
                return layout
        raise RuntimeError(f"Could not sample circular placement layout for seed {seed}")

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        p = layout.parameters
        if layout.joint_state or set(p) != {"center_x_env_m", "center_y_env_m", "radius_m", "start_angle_deg"}:
            raise ValueError("circular layout requires center, radius and start angle")
        for name, bounds in (("center_x_env_m", self.config.center_x_range_env_m), ("center_y_env_m", self.config.center_y_range_env_m)):
            if not bounds[0] <= p[name] <= bounds[1]:
                raise ValueError("center outside configured range")
        if p["radius_m"] not in self.config.radius_values_m or p["start_angle_deg"] not in self.config.start_angle_values_deg:
            raise ValueError("radius or angle outside configured choices")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        super().validate_layout(context, layout)
        targets = target_positions_env_xy_m(layout.parameters)
        extent_m = math.hypot(*self.goal.object_size_m[:2]) / 2
        gap_m = 2 * extent_m + self.config.layout.minimum_object_gap_m
        for target in targets:
            if not all(lo + extent_m <= value <= hi - extent_m for value, (lo, hi) in zip(target, (context.x_range_m, context.y_range_m), strict=True)):
                raise ValueError("all targets must fit on the table")
        if any(math.dist(a, b) < gap_m for a, b in itertools.combinations(targets, 2)):
            raise ValueError("target objects must not overlap")
        center = (layout.parameters["center_x_env_m"], layout.parameters["center_y_env_m"])
        for asset in layout.assets.values():
            if not all(lo <= value <= hi for value, (lo, hi) in zip(asset.position_m[:2], (self.config.source_x_range_env_m, self.config.source_y_range_env_m), strict=True)):
                raise ValueError("object outside source region")
            if any(math.dist(asset.position_m[:2], point) < gap_m for point in (*targets, center)):
                raise ValueError("initial objects must leave targets and center clear")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        p = layout.parameters
        return self.instruction.format(
            radius_cm=AnswerUnit.LENGTH.format(p["radius_m"]),
            angles_deg=", ".join(AnswerUnit.ANGLE.format((p["start_angle_deg"] + 120 * i) % 360) for i in range(3)),
            position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.position_tolerance_m),
            qa_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa.position_tolerance_m),
        )

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        p = layout.parameters
        x, y, z = p["center_x_env_m"], p["center_y_env_m"], context.table_top_z_m + 0.0005
        identity = (0.0, 0.0, 0.0, 1.0)
        white = (0.95, 0.95, 0.95)
        return TaskVisuals(meshes=protractor_meshes((x, y, z), max(self.config.radius_values_m)) if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED else (), cuboids=(
            VisualCuboid((x, y, z + 0.0001), (0.020, 0.020, 0.001), identity, (0.95, 0.04, 0.04)),
            VisualCuboid((x + 0.025, y, z), (0.05, 0.006, 0.001), identity, white),
            VisualCuboid((x + 0.046, y - 0.004, z), (0.018, 0.006, 0.001), quaternion_xyzw_from_rpy(0, 0, math.pi / 4), white),
            VisualCuboid((x + 0.046, y + 0.004, z), (0.018, 0.006, 0.001), quaternion_xyzw_from_rpy(0, 0, -math.pi / 4), white),
        ))
