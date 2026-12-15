"""Push a centered rigid object to a fixed tabletop target."""

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import torch
from pydantic import Field, model_validator
from torch import Tensor

from robometricx.config.base import Position2, PositiveFloat, PositiveInt, Quaternion, require_unit_quaternion
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectPositions, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals
from .visuals import ruler_visuals

DIRECTIONS = {"+X": (1.0, 0.0), "-X": (-1.0, 0.0),
              "+Y": (0.0, 1.0), "-Y": (0.0, -1.0)}
PARAMETERS = ("initial_x_env_m", "initial_y_env_m", "initial_z_env_m",
              "target_x_env_m", "target_y_env_m", "direction_x", "direction_y", "distance_m")


class PushObjectTaskConfig(TaskConfig):
    task: Literal["push_object"] = "push_object"
    directions: tuple[Literal["+X", "-X", "+Y", "-Y"], ...] = Field(min_length=1)
    distance_range_cm: tuple[PositiveInt, PositiveInt]
    initial_x_range_env_m: Position2
    initial_y_range_env_m: Position2
    rest_orientation_env_xyzw: Quaternion
    position_tolerance_m: PositiveFloat
    qa_position_tolerance_m: PositiveFloat = 0.001

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        for name in ("distance_range_cm", "initial_x_range_env_m", "initial_y_range_env_m"):
            lower, upper = getattr(self, name)
            if lower > upper:
                raise ValueError(f"{name} must be ordered")
        if len(set(self.directions)) != len(self.directions):
            raise ValueError("directions must be unique")
        require_unit_quaternion(self.rest_orientation_env_xyzw, "rest_orientation_env_xyzw")
        return self


@dataclass(frozen=True, slots=True)
class PushObjectGoal:
    object_name: str
    object_size_m: tuple[float, float, float]
    config: PushObjectTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions": ObjectPositions((self.object_name,)),
            "parameters": LayoutParameters(PARAMETERS),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        object_position_env_m = observation["positions"][:, 0]
        parameters = observation["parameters"]
        target_error_env_m = object_position_env_m[:, :2] - parameters[:, 3:5]
        distance_error_m = target_error_env_m.norm(dim=-1)
        finite = torch.stack([value.flatten(1).isfinite().all(1) for value in observation.values()]).all(0)
        success = finite & (distance_error_m <= self.config.position_tolerance_m)
        return {"position_error_m": distance_error_m, "success": success}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not value.isfinite().all() for value in observation.values()):
            return EvaluationResult(success=False, progress=0.0, failure_reason="Non-finite observation")
        measured = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        metrics = {name: float(value[0].item()) for name, value in measured.items() if name != "success"}
        metrics.update(zip(PARAMETERS, observation["parameters"].tolist(), strict=True))
        metrics.update({f"final_{axis}_env_m": value for axis, value in
                        zip("xyz", observation["positions"][0].tolist(), strict=True)})
        metrics.update(position_tolerance_m=self.config.position_tolerance_m,
                       endpoint_condition_satisfied=float(measured["success"][0].item()),
                       push_process_verified=0.0)
        success = bool(measured["success"][0].item())
        return EvaluationResult(
            success=success, progress=max(0.0, 1.0-metrics["position_error_m"]/metrics["distance_m"]),
            metrics=metrics, failure_reason=None if success else "Center is outside target tolerance",
        )


@dataclass(frozen=True, slots=True)
class InitialObjectCenterGoal:
    object_name: str
    object_size_m: tuple[float, float, float]
    position_tolerance_m: float

    def answer_fields(self) -> tuple[str, ...]:
        return ('center_x_env_m', 'center_y_env_m')

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            field: AnswerField(
                f'Initial geometric center projected onto the tabletop: environment-frame {axis} coordinate.',
                AnswerUnit.LENGTH,
            ) for field, axis in zip(self.answer_fields(), ('X', 'Y'), strict=True)
        }

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {'positions': ObjectPositions((self.object_name,))}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        positions_env_m = observation['positions']
        return torch.zeros(positions_env_m.shape[0], dtype=torch.bool, device=positions_env_m.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0, metrics={'report_coverage': 0.0},
                                failure_reason='No initial object center coordinates submitted')

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()):
            raise ValueError('Submit exactly center_x_env_m and center_y_env_m')
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in answers.values()):
            raise ValueError('Object center coordinates must be finite numbers in meters')
        center_position_env_m = layout.assets[self.object_name].position_m
        position_error_m = math.hypot(answers['center_x_env_m'] - center_position_env_m[0],
                                     answers['center_y_env_m'] - center_position_env_m[1])
        success = position_error_m <= self.position_tolerance_m + 1e-12
        return EvaluationResult(
            success=success, progress=float(success), metrics={
                'report_coverage': 1.0,
                'estimated_center_x_env_m': answers['center_x_env_m'],
                'estimated_center_y_env_m': answers['center_y_env_m'],
                'true_center_x_env_m': center_position_env_m[0],
                'true_center_y_env_m': center_position_env_m[1],
                'position_error_m': position_error_m, 'position_tolerance_m': self.position_tolerance_m,
            }, failure_reason=None if success else 'Initial object center error exceeds the configured tolerance',
        )


class PushObjectTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        return {}

    config: PushObjectTaskConfig
    objects: RigidObjects
    goal: PushObjectGoal | InitialObjectCenterGoal

    def __init__(self, config: PushObjectTaskConfig, objects: RigidObjects) -> None:
        if len(objects.assets) != 1:
            raise ValueError("push_object requires exactly one dynamic centered rigid object")
        name, asset = next(iter(objects.assets.items()))
        mesh = objects.planning_mesh(name, 0.00001)
        size_m = objects.metadata[name].size
        if asset.kinematic or mesh is None:
            raise ValueError("push_object requires a dynamic collision mesh")
        vertices = mesh.vertices_m
        lower, upper = vertices.min(0), vertices.max(0)
        if (not np.allclose(lower, -upper, atol=1e-5)
                or not np.allclose(upper-lower, size_m, atol=1e-5)):
            raise ValueError("push_object requires collision bounds centered at the rigid-body origin and matching metadata")
        if config.evaluation.mode == EvaluationMode.QA:
            goal = InitialObjectCenterGoal(name, size_m, config.qa_position_tolerance_m)
        else:
            goal = PushObjectGoal(name, size_m, config)
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        dx, dy = DIRECTIONS[rng.choice(self.config.directions)]
        distance_m = rng.randint(*self.config.distance_range_cm) / 100
        for _ in range(self.config.layout.layout_sampling_attempts):
            x_env_m = rng.uniform(*self.config.initial_x_range_env_m)
            y_env_m = rng.uniform(*self.config.initial_y_range_env_m)
            z_env_m = context.table_top_z_m + self.goal.object_size_m[2]/2 + self.config.layout.spawn_clearance_m
            layout = TaskLayout(task_id=self.task_id, seed=seed, assets={
                self.goal.object_name: AssetPlacement(position_m=(x_env_m, y_env_m, z_env_m),
                                                      orientation_xyzw=self.config.rest_orientation_env_xyzw),
            }, parameters=dict(zip(PARAMETERS, (
                x_env_m, y_env_m, z_env_m, x_env_m+dx*distance_m, y_env_m+dy*distance_m,
                dx, dy, distance_m,
            ), strict=True)))
            try:
                self.validate_layout(context, layout)
            except ValueError:
                continue
            return layout
        raise ValueError(f"No feasible push layout for seed {seed}; check initial and workspace ranges")

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state or set(layout.parameters) != set(PARAMETERS):
            raise ValueError("push layout requires fixed initial, target, direction and distance parameters")
        p = layout.parameters
        direction = (p["direction_x"], p["direction_y"])
        if direction not in [DIRECTIONS[name] for name in self.config.directions]:
            raise ValueError("push direction is not configured")
        distance_cm = round(p["distance_m"]*100, 10)
        if (not self.config.distance_range_cm[0] <= distance_cm <= self.config.distance_range_cm[1]
                or not distance_cm.is_integer()):
            raise ValueError("push distance is outside the configured range")
        pose = layout.assets[self.goal.object_name]
        if pose.orientation_xyzw != self.config.rest_orientation_env_xyzw:
            raise ValueError("initial push object must rest in its configured orientation")
        for axis, coordinate in zip("xyz", pose.position_m, strict=True):
            if not math.isclose(p[f"initial_{axis}_env_m"], coordinate, abs_tol=1e-8):
                raise ValueError("initial reference must match the object geometric center")
        for axis, component in zip("xy", direction, strict=True):
            if not math.isclose(p[f"target_{axis}_env_m"], p[f"initial_{axis}_env_m"]+component*p["distance_m"], abs_tol=1e-8):
                raise ValueError("target must equal initial reference plus direction times distance")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        p = layout.parameters
        spawn_z_env_m = context.table_top_z_m + self.goal.object_size_m[2]/2 + self.config.layout.spawn_clearance_m
        if not math.isclose(p["initial_z_env_m"], spawn_z_env_m, abs_tol=1e-9):
            raise ValueError("push object must start at its tabletop spawn height")
        radius_m = math.hypot(*self.goal.object_size_m[:2])/2 + 0.01
        for axis, initial_range, placement_range, table_center, table_size in zip(
            "xy",
            (self.config.initial_x_range_env_m, self.config.initial_y_range_env_m),
            (context.x_range_m, context.y_range_m), context.table.position_m[:2], context.table.size_m[:2], strict=True,
        ):
            if not initial_range[0] <= p[f"initial_{axis}_env_m"] <= initial_range[1]:
                raise ValueError("initial center is outside the configured initial range")
            lower = max(placement_range[0], table_center-table_size/2)+radius_m
            upper = min(placement_range[1], table_center+table_size/2)-radius_m
            if any(not lower <= p[f"{name}_{axis}_env_m"] <= upper for name in ("initial", "target")):
                raise ValueError("push footprint and scale ticks must fit inside the tabletop workspace")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        p = layout.parameters
        direction = next(name for name, vector in DIRECTIONS.items() if vector == (p["direction_x"], p["direction_y"]))
        return self.instruction.format(direction=direction, distance_cm=AnswerUnit.LENGTH.format(p["distance_m"]),
                                       position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.position_tolerance_m),
                                       qa_position_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa_position_tolerance_m))

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        if self.config.evaluation.mode != EvaluationMode.VISUAL_ASSISTED:
            return TaskVisuals()
        p = layout.parameters
        footprint_diagonal_m = math.hypot(*self.goal.object_size_m[:2])
        offset_m = footprint_diagonal_m/2+0.045
        return ruler_visuals(
            (p['initial_x_env_m']-p['direction_y']*offset_m,
             p['initial_y_env_m']+p['direction_x']*offset_m, context.table_top_z_m),
            (p['direction_x'], p['direction_y']), 0, self.config.distance_range_cm[1]*10,
        )
