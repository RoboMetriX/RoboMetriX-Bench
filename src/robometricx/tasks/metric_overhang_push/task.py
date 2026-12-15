"""Push a board to a signed overhang relative to a fixed platform edge."""

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from typing import Literal, Self

import numpy as np
import torch
from pydantic import Field, model_validator
from torch import Tensor

from robometricx.config.base import Position2, PositiveFloat, PositiveInt
from robometricx.skills.geometry import quaternion_xyzw_from_rpy
from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectOrientations, ObjectPositions, ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals
from .visuals import ruler_visuals

DIRECTIONS = {"+X": (1., 0.), "-X": (-1., 0.), "+Y": (0., 1.), "-Y": (0., -1.)}
PARAMETERS = ("direction_x", "direction_y", "edge_x_env_m", "edge_y_env_m",
              "surface_z_env_m", "initial_overhang_m", "target_overhang_m")


class MetricOverhangPushTaskConfig(TaskConfig):
    task: Literal["metric_overhang_push"] = "metric_overhang_push"
    directions: tuple[Literal["+X", "-X", "+Y", "-Y"], ...] = Field(min_length=1)
    target_range_cm: tuple[PositiveInt, PositiveInt]
    initial_overhang_range_cm: Position2
    platform_x_range_env_m: Position2
    platform_y_range_env_m: Position2
    length_tolerance_m: PositiveFloat = 0.001
    qa_tolerance_m: PositiveFloat = 0.001
    angle_tolerance_deg: PositiveFloat = 3.0

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        for bounds in (self.target_range_cm, self.initial_overhang_range_cm,
                       self.platform_x_range_env_m, self.platform_y_range_env_m):
            if bounds[0] > bounds[1]:
                raise ValueError("Ranges must be ordered")
        if self.initial_overhang_range_cm[1] >= 0 or len(set(self.directions)) != len(self.directions):
            raise ValueError("Initial board must be inside the edge and directions unique")
        return self


@dataclass(frozen=True, slots=True)
class OverhangGoal:
    board_size_m: tuple[float, float, float]
    platform_size_m: tuple[float, float, float]
    config: MetricOverhangPushTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {"positions": ObjectPositions(("board", "platform")),
                "orientations": ObjectOrientations(("board", "platform")),
                "parameters": LayoutParameters(PARAMETERS)}

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        positions = observation["positions"]
        quaternion = observation["orientations"][:, 0]
        norm = quaternion.norm(dim=-1)
        q = quaternion / norm[:, None].clamp_min(1e-8)
        x, y, z, w = q.unbind(-1)
        rotation = torch.stack((
            1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
            2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
            2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
        ), -1).reshape(-1, 3, 3)
        corners = positions.new_tensor(tuple(product(*[(-v/2, v/2) for v in self.board_size_m])))
        vertices = torch.einsum("bij,kj->bki", rotation, corners) + positions[:, :1]
        p = observation["parameters"]
        direction = p[:, :2]
        lateral = torch.stack((-direction[:, 1], direction[:, 0]), -1)
        relative = vertices[:, :, :2] - p[:, None, 2:4]
        along = (relative * direction[:, None]).sum(-1)
        across = (relative * lateral[:, None]).sum(-1)
        actual = along.amax(-1)
        error = (actual-p[:, 6]).abs()
        width = self.platform_size_m[1]
        heading_cross = rotation[:, 0, 0]*direction[:, 1] - rotation[:, 1, 0]*direction[:, 0]
        heading_dot = (rotation[:, :2, 0]*direction).sum(-1)
        heading_error = torch.rad2deg(torch.atan2(heading_cross, heading_dot)).abs()
        finite = torch.stack([v.flatten(1).isfinite().all(1) for v in observation.values()]).all(0)
        success = (finite & (norm > 1e-8) & (error <= self.config.length_tolerance_m+1e-9)
                   & (heading_error <= self.config.angle_tolerance_deg)
                   & (across.abs().amax(-1) <= width/2))
        return {"actual_overhang_m": actual, "absolute_error_m": error, "success": success}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not value.isfinite().all() for value in observation.values()):
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason="Non-finite observation")
        values = self._measure({k: v.unsqueeze(0) for k, v in observation.items()})
        success = bool(values["success"][0])
        metrics = {k: float(v[0]) for k, v in values.items() if k != "success"}
        metrics.update(zip(PARAMETERS, observation["parameters"].tolist(), strict=True))
        metrics.update(length_tolerance_m=self.config.length_tolerance_m,
                       push_process_verified=0., endpoint_condition_satisfied=float(success))
        return EvaluationResult(success=success, progress=float(success), metrics=metrics,
                                failure_reason=None if success else "Overhang, heading or platform side boundary condition not met")


@dataclass(frozen=True, slots=True)
class InitialOverhangGoal(OverhangGoal):
    def answer_fields(self) -> tuple[str, ...]:
        return ("initial_overhang_m",)

    def answer_schema(self) -> dict[str, AnswerField]:
        return {"initial_overhang_m": AnswerField(
            "Initial signed board-front distance from the platform edge: beyond positive, inside negative.",
            AnswerUnit.LENGTH,
        )}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return torch.zeros(observation["positions"].shape[0], dtype=torch.bool, device=observation["positions"].device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.,
                                failure_reason="No signed distance submitted")

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()):
            raise ValueError("Submit exactly initial_overhang_m")
        value = answers["initial_overhang_m"]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("initial_overhang_m must be a finite number in meters")
        truth = layout.parameters["initial_overhang_m"]
        error = abs(value-truth)
        success = error <= self.config.qa_tolerance_m+1e-12
        return EvaluationResult(success=success, progress=float(success),
                                metrics={"estimated_overhang_m": value, "initial_overhang_m": truth,
                                         "absolute_error_m": error, "length_tolerance_m": self.config.qa_tolerance_m},
                                failure_reason=None if success else "Signed distance error exceeds tolerance")


class MetricOverhangPushTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        positions_env_m = observation["positions"]
        orientations_env_xyzw = observation["orientations"]
        norms = orientations_env_xyzw.norm(dim=-1)
        unit = orientations_env_xyzw / norms[:, None].clamp_min(1e-8)
        valid = bool(positions_env_m.isfinite().all() & orientations_env_xyzw.isfinite().all() & (norms > 1e-8).all())
        p = observation["parameters"]
        direction_env_xy = p[:2]
        lateral_env_xy = torch.stack((-direction_env_xy[1], direction_env_xy[0]))
        offset_env_xy_m = positions_env_m[0, :2] - p[2:4]
        along_m = (offset_env_xy_m * direction_env_xy).sum().item()
        across_m = (offset_env_xy_m * lateral_env_xy).sum().item()
        length_m, width_m, _ = self.goal.platform_size_m
        above = valid and -length_m <= along_m <= 0 and abs(across_m) <= width_m / 2 and bool(positions_env_m[0, 2] >= p[4])
        up_dot = 1 - 2 * (unit[0, 0].square() + unit[0, 1].square())
        return {"board": {"above_platform": above,
                          "upright": valid and bool(up_dot >= math.cos(math.radians(5)))}}

    config: MetricOverhangPushTaskConfig
    objects: RigidObjects
    goal: OverhangGoal | InitialOverhangGoal

    def __init__(self, config: MetricOverhangPushTaskConfig, objects: RigidObjects) -> None:
        if set(objects.assets) != {"board", "platform"} or objects.assets["board"].kinematic or not objects.assets["platform"].kinematic:
            raise ValueError("Require a dynamic board and a fixed platform")
        for name in objects.assets:
            mesh = objects.planning_mesh(name, 0.00001)
            size = objects.metadata[name].size
            expected = np.asarray(tuple(product(*[(-v/2, v/2) for v in size])))
            if mesh is None or not all(np.any(np.all(np.isclose(mesh.vertices_m, v, atol=1e-6), axis=1)) for v in expected):
                raise ValueError("Require centered rectangular collision geometry matching metadata")
        board, platform = (objects.metadata[n].size for n in ("board", "platform"))
        if (board[0]-config.initial_overhang_range_cm[0]/100 > platform[0]
                or board[1] >= platform[1]):
            raise ValueError("Initial board footprint must fit on the platform")
        goal_type = InitialOverhangGoal if config.evaluation.mode == EvaluationMode.QA else OverhangGoal
        super().__init__(task_id=config.task, config=config, objects=objects,
                         goal=goal_type(board, platform, config))

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        dx, dy = DIRECTIONS[rng.choice(self.config.directions)]
        target = rng.randint(*self.config.target_range_cm)/100
        initial = rng.uniform(*self.config.initial_overhang_range_cm)/100
        heading = math.atan2(dy, dx)
        orientation = quaternion_xyzw_from_rpy(0., 0., heading)
        length, width, height = self.goal.platform_size_m
        board_length, _, board_height = self.goal.board_size_m
        for _ in range(self.config.layout.layout_sampling_attempts):
            cx = rng.uniform(*self.config.platform_x_range_env_m)
            cy = rng.uniform(*self.config.platform_y_range_env_m)
            edge = (cx+dx*length/2, cy+dy*length/2)
            surface = context.table_top_z_m+height
            layout = TaskLayout(task_id=self.task_id, seed=seed, assets={
                "platform": AssetPlacement(position_m=(cx, cy, context.table_top_z_m+height/2), orientation_xyzw=orientation),
                "board": AssetPlacement(position_m=(edge[0]+dx*(initial-board_length/2),
                                                    edge[1]+dy*(initial-board_length/2), surface+board_height/2),
                                        orientation_xyzw=orientation),
            }, parameters=dict(zip(PARAMETERS, (dx, dy, *edge, surface, initial, target), strict=True)))
            try:
                self.validate_layout(context, layout)
            except ValueError:
                continue
            return layout
        raise ValueError("No feasible overhang layout; check workspace and dimensions")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        p = layout.parameters
        if set(p) != set(PARAMETERS) or layout.joint_state:
            raise ValueError("Overhang layout requires fixed episode geometry parameters")
        dx, dy = p["direction_x"], p["direction_y"]
        if (dx, dy) not in [DIRECTIONS[d] for d in self.config.directions]:
            raise ValueError("Invalid configured pushing direction")
        initial, target = p["initial_overhang_m"], p["target_overhang_m"]
        if not (self.config.initial_overhang_range_cm[0]/100 <= initial <= self.config.initial_overhang_range_cm[1]/100
                and self.config.target_range_cm[0]/100 <= target <= self.config.target_range_cm[1]/100
                and math.isclose(target*100, round(target*100), abs_tol=1e-8)):
            raise ValueError("Overhang outside configured sampling ranges")
        platform = layout.assets["platform"]
        length, _, height = self.goal.platform_size_m
        edge = (platform.position_m[0]+dx*length/2, platform.position_m[1]+dy*length/2)
        surface = context.table_top_z_m+height
        expected = (*edge, surface)
        if any(not math.isclose(v, e, abs_tol=1e-8) for v, e in zip(
                (p["edge_x_env_m"], p["edge_y_env_m"], p["surface_z_env_m"]), expected, strict=True)):
            raise ValueError("Edge and surface must match the initial platform geometry")
        expected_orientation = quaternion_xyzw_from_rpy(0., 0., math.atan2(dy, dx))
        board = layout.assets["board"]
        expected_board = (edge[0]+dx*(initial-self.goal.board_size_m[0]/2),
                          edge[1]+dy*(initial-self.goal.board_size_m[0]/2),
                          surface+self.goal.board_size_m[2]/2)
        if (platform.orientation_xyzw != expected_orientation or board.orientation_xyzw != expected_orientation
                or not math.isclose(platform.position_m[2], context.table_top_z_m+height/2, abs_tol=1e-8)
                or any(not math.isclose(v, e, abs_tol=1e-8) for v, e in zip(board.position_m, expected_board, strict=True))):
            raise ValueError("Initial board pose must match the signed overhang and platform height")
        for name in ("platform", "board"):
            size = self.objects.metadata[name].size
            pose = layout.assets[name]
            for final in (False, True):
                shift = p["target_overhang_m"]-p["initial_overhang_m"] if name == "board" and final else 0.
                for index, (d, extent) in enumerate(((dx, abs(dx)*size[0]+abs(dy)*size[1]),
                                                    (dy, abs(dy)*size[0]+abs(dx)*size[1]))):
                    coordinate = pose.position_m[index]+d*shift
                    lower = context.table.position_m[index]-context.table.size_m[index]/2
                    upper = context.table.position_m[index]+context.table.size_m[index]/2
                    if not lower+extent/2 <= coordinate <= upper-extent/2:
                        raise ValueError("Initial or target footprint outside tabletop")
                    if name == "board":
                        lower, upper = (context.x_range_m, context.y_range_m)[index]
                        if not lower <= coordinate <= upper:
                            raise ValueError("Board center outside robot placement area")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        p = layout.parameters
        direction = next(k for k, v in DIRECTIONS.items() if v == (p["direction_x"], p["direction_y"]))
        return self.instruction.format(direction=direction, target_cm=AnswerUnit.LENGTH.format(p["target_overhang_m"]),
                                       tolerance_cm=AnswerUnit.LENGTH.format(self.config.length_tolerance_m),
                                       qa_tolerance_cm=AnswerUnit.LENGTH.format(self.config.qa_tolerance_m),
                                       angle_tolerance_deg=AnswerUnit.ANGLE.format(self.config.angle_tolerance_deg))

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        if self.config.evaluation.mode != EvaluationMode.VISUAL_ASSISTED:
            return TaskVisuals()
        p = layout.parameters
        dx, dy = p["direction_x"], p["direction_y"]
        offset_m = self.goal.board_size_m[1]/2+0.035
        return ruler_visuals(
            (p['edge_x_env_m']-dy*offset_m, p['edge_y_env_m']+dx*offset_m, p['surface_z_env_m']),
            (dx, dy), math.floor(self.config.initial_overhang_range_cm[0]*10), self.config.target_range_cm[1]*10,
            self.goal.board_size_m[2]-0.002,
        )
