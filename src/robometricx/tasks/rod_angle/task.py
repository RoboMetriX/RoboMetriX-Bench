"""Place a directed rod inside a disk at a clockwise angle to a fixed rod."""

import math
import random
from collections.abc import Mapping
from typing import Literal
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from torch import Tensor

from robometricx.config.base import Position2, PositiveFloat
from robometricx.skills.geometry import rotate_vector_xyzw
from robometricx.tasks.common.answers import AnswerField, AnswerUnit, UnroundedAnswerField
from robometricx.tasks.common.evaluation import (
    BatchedEvaluatorObservation, EvaluationResult, EvaluatorObservation,
    LayoutParameters, ObjectOrientations, ObjectPositions,
    ObservationSource,
)
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.rigid_object import RigidObjects
from robometricx.tasks.common.task import EvaluationMode, Task, TaskConfig
from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid, VisualMesh
from .visuals import scale_label

ROD_NAMES = ("reference_rod", "movable_rod")
PARAMETERS = ("target_angle_deg", "reference_heading_env_deg", "target_heading_env_deg",
              "region_center_x_env_m", "region_center_y_env_m", "region_radius_m")


class RodAngleTaskConfig(TaskConfig):
    task: Literal["rod_angle"] = "rod_angle"
    angle_tolerance_deg: PositiveFloat
    qa_angle_tolerance_deg: PositiveFloat = 0.5
    reference_center_env_m: Position2
    movable_center_env_m: Position2
    region_center_env_m: Position2
    region_radius_m: PositiveFloat

def _rotation_env(rod_orientation_env_xyzw: Tensor) -> Tensor:
    q = rod_orientation_env_xyzw / rod_orientation_env_xyzw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z, w = q.unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), dim=-1).reshape(*q.shape[:-1], 3, 3)


@dataclass(frozen=True, slots=True)
class RodAngleGoal:
    object_size_m: tuple[float, float, float]
    config: RodAngleTaskConfig

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {
            "positions": ObjectPositions(ROD_NAMES),
            "orientations": ObjectOrientations(ROD_NAMES),
            "parameters": LayoutParameters(PARAMETERS),
        }

    def _measure(self, observation: BatchedEvaluatorObservation) -> dict[str, Tensor]:
        rod_positions_env_m = observation["positions"]
        rod_orientations_env_xyzw = observation["orientations"]
        rod_rotation_env = _rotation_env(rod_orientations_env_xyzw)
        rod_forward_env = rod_rotation_env[..., :, 0]
        rod_headings_env_deg = torch.rad2deg(torch.atan2(rod_forward_env[..., 1], rod_forward_env[..., 0])) % 360
        p = observation["parameters"]
        actual_angle_deg = (rod_headings_env_deg[:, 0] - rod_headings_env_deg[:, 1]) % 360
        difference_deg = (actual_angle_deg - p[:, 0]).abs()
        angle_error_deg = torch.minimum(difference_deg, 360 - difference_deg)
        movable_rotation_env = rod_rotation_env[:, 1]
        movable_position_env_m = rod_positions_env_m[:, 1]
        half_size_m = rod_positions_env_m.new_tensor(self.object_size_m) / 2
        corners_rod_m = rod_positions_env_m.new_tensor(tuple(product((-1, 1), repeat=3))) * half_size_m
        corners_env_m = corners_rod_m @ movable_rotation_env.transpose(-1, -2) + movable_position_env_m[:, None, :]
        corner_distances_squared_m2 = (corners_env_m[..., :2] - p[:, None, 3:5]).square().sum(-1)
        inside = (corner_distances_squared_m2 <= (p[:, 5:6] + 1e-6).square()).all(-1)

        finite = torch.stack([value.flatten(1).isfinite().all(1) for value in observation.values()]).all(0)
        valid = finite & (rod_orientations_env_xyzw.norm(dim=-1) > 1e-8).all(1)
        angle_satisfied = angle_error_deg <= self.config.angle_tolerance_deg
        success = valid & angle_satisfied & inside
        return {
            "target_angle_deg": p[:, 0], "reference_heading_env_deg": rod_headings_env_deg[:, 0],
            "target_heading_env_deg": p[:, 2], "movable_heading_env_deg": rod_headings_env_deg[:, 1],
            "actual_clockwise_angle_deg": actual_angle_deg,
            "angle_error_deg": angle_error_deg, "angle_satisfied": angle_satisfied,
            "inside_region": inside,
            "endpoint_condition_satisfied": success, "valid": valid, "success": success,
        }

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self._measure(observation)["success"]

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        if any(not value.isfinite().all() for value in observation.values()):
            return EvaluationResult(success=False, progress=0.0,
                                    failure_reason="Non-finite observation")
        values = self._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        metrics = {key: float(value[0].item()) for key, value in values.items() if key not in ("success", "valid")}
        metrics["angle_tolerance_deg"] = self.config.angle_tolerance_deg
        success = bool(values["success"][0].item())
        conditions = (("angle_satisfied", "Directed angle is outside tolerance"),
                      ("inside_region", "Rod is not entirely inside the disk"))
        reasons = [reason for key, reason in conditions if not metrics[key]]
        if not bool(values["valid"][0].item()):
            reasons.append("Invalid rod orientation")
        return EvaluationResult(success=success, progress=sum(metrics[key] for key, _ in conditions) / len(conditions),
                                metrics=metrics, failure_reason=None if success else "; ".join(reasons))


@dataclass(frozen=True, slots=True)
class ReferenceHeadingGoal:
    angle_tolerance_deg: float

    def answer_fields(self) -> tuple[str, ...]:
        return ('reference_heading_env_deg',)

    def answer_schema(self) -> dict[str, AnswerField]:
        return {'reference_heading_env_deg': UnroundedAnswerField(
            'Initial fixed reference rod heading from blue tail to red head projected onto the tabletop, '
            'counterclockwise from environment +X viewed from above, in [0, 360).',
            AnswerUnit.ANGLE,
        )}

    def observation_sources(self, context: PlacementContext) -> dict[str, ObservationSource]:
        return {'orientations': ObjectOrientations(('reference_rod',))}

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        orientations_env_xyzw = observation['orientations']
        return torch.zeros(orientations_env_xyzw.shape[0], dtype=torch.bool, device=orientations_env_xyzw.device)

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        return EvaluationResult(success=False, progress=0.0, metrics={'report_coverage': 0.0},
                                failure_reason='No reference rod heading submitted')

    def evaluate_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> EvaluationResult:
        if set(answers) != set(self.answer_fields()):
            raise ValueError('Submit exactly reference_heading_env_deg')
        heading_env_deg = answers['reference_heading_env_deg']
        if (type(heading_env_deg) not in (int, float) or not math.isfinite(heading_env_deg)
                or not 0 <= heading_env_deg < 360):
            raise ValueError('Reference heading must be a finite number in [0, 360) degrees')
        heading_env_deg = AnswerUnit.ANGLE.quantize(heading_env_deg) % 360
        forward_env = rotate_vector_xyzw(layout.assets['reference_rod'].orientation_xyzw, (1.0, 0.0, 0.0))
        true_heading_env_deg = math.degrees(math.atan2(forward_env[1], forward_env[0])) % 360
        difference_deg = abs(heading_env_deg - true_heading_env_deg)
        angle_error_deg = min(difference_deg, 360 - difference_deg)
        success = angle_error_deg <= self.angle_tolerance_deg + 1e-12
        return EvaluationResult(
            success=success, progress=float(success), metrics={
                'report_coverage': 1.0,
                'estimated_reference_heading_env_deg': heading_env_deg,
                'true_reference_heading_env_deg': true_heading_env_deg,
                'angle_error_deg': angle_error_deg, 'angle_tolerance_deg': self.angle_tolerance_deg,
            }, failure_reason=None if success else 'Reference heading error exceeds the configured tolerance',
        )


class RodAngleTask(Task):
    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        values = self.goal._measure({name: value.unsqueeze(0) for name, value in observation.items()})
        return {"movable_rod": {"inside_region": bool(values["valid"][0] & values["inside_region"][0])}}

    config: RodAngleTaskConfig
    objects: RigidObjects
    goal: RodAngleGoal | ReferenceHeadingGoal

    def __init__(self, config: RodAngleTaskConfig, objects: RigidObjects) -> None:
        if tuple(objects.assets) != ROD_NAMES:
            raise ValueError("rod_angle requires reference_rod followed by movable_rod")
        if not objects.assets["reference_rod"].kinematic or objects.assets["movable_rod"].kinematic:
            raise ValueError("the reference must be kinematic and the movable rod dynamic")
        for name in ROD_NAMES:
            mesh = objects.planning_mesh(name, 0.00001)
            size_m = objects.metadata[name].size
            if (mesh is None or len(mesh.vertices_m) != 8
                    or not np.allclose(mesh.vertices_m.min(0), -np.asarray(size_m)/2, atol=1e-6)
                    or not np.allclose(mesh.vertices_m.max(0), np.asarray(size_m)/2, atol=1e-6)
                    or size_m[0] < 3 * max(size_m[1:])):
                raise ValueError("rods require centered cuboid geometry with local +X pointing to the head")
        size_m = objects.metadata["movable_rod"].size
        if config.region_radius_m < math.hypot(*size_m[:2])/2 + 0.04:
            raise ValueError("the disk must leave at least 4 cm of center freedom at every heading")
        if config.angle_tolerance_deg >= 90:
            raise ValueError("angle tolerance must distinguish rod directions")
        if config.evaluation.mode == EvaluationMode.QA:
            goal = ReferenceHeadingGoal(config.qa_angle_tolerance_deg)
        else:
            goal = RodAngleGoal(size_m, config)
        super().__init__(task_id=config.task, config=config, objects=objects, goal=goal)

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = random.Random(seed)
        target_angle_deg = rng.randint(30, 270)
        reference_heading_env_deg = rng.randrange(360)
        movable_heading_env_deg = rng.randrange(360)
        assets = {}
        for name, center_env_m, heading_env_deg in (
            ("reference_rod", self.config.reference_center_env_m, reference_heading_env_deg),
            ("movable_rod", self.config.movable_center_env_m, movable_heading_env_deg),
        ):
            half_yaw_rad = math.radians(heading_env_deg)/2
            assets[name] = AssetPlacement(
                position_m=(*center_env_m, context.table_top_z_m + self.metadata[name].size[2]/2
                            + self.config.layout.spawn_clearance_m),
                orientation_xyzw=(0.0, 0.0, math.sin(half_yaw_rad), math.cos(half_yaw_rad)),
            )
        layout = TaskLayout(task_id=self.task_id, seed=seed, assets=assets, parameters=dict(zip(PARAMETERS, (
            target_angle_deg, reference_heading_env_deg, (reference_heading_env_deg-target_angle_deg) % 360,
            *self.config.region_center_env_m, self.config.region_radius_m,
        ), strict=True)))
        self.validate_layout(context, layout)
        return layout

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        super().validate_asset_layout(layout)
        if layout.joint_state or set(layout.parameters) != set(PARAMETERS):
            raise ValueError("rod layout requires angle, heading and disk parameters")
        p = layout.parameters
        if not 30 <= p["target_angle_deg"] <= 270 or not float(p["target_angle_deg"]).is_integer():
            raise ValueError("target angle must be an integer in [30, 270]")
        if not 0 <= p["reference_heading_env_deg"] < 360:
            raise ValueError("reference heading must be in [0, 360)")
        target_heading_env_deg = (p["reference_heading_env_deg"] - p["target_angle_deg"]) % 360
        if not math.isclose(p["target_heading_env_deg"], target_heading_env_deg, abs_tol=1e-8):
            raise ValueError("target heading must use the clockwise directed angle")
        if (p["region_center_x_env_m"], p["region_center_y_env_m"], p["region_radius_m"]) != (
            *self.config.region_center_env_m, self.config.region_radius_m,
        ):
            raise ValueError("disk parameters must match the task config")
        for name, center_env_m in (("reference_rod", self.config.reference_center_env_m),
                                   ("movable_rod", self.config.movable_center_env_m)):
            if layout.assets[name].position_m[:2] != center_env_m:
                raise ValueError("initial rod centers must match the task config")
        q = layout.assets["reference_rod"].orientation_xyzw
        heading_env_deg = math.degrees(2 * math.atan2(q[2], q[3])) % 360
        if abs((heading_env_deg-p["reference_heading_env_deg"]+180) % 360-180) > 1e-8:
            raise ValueError("reference heading must match its actual initial orientation")

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        self.validate_asset_layout(layout)
        super().validate_layout(context, layout)
        for axis, center_env_m, bounds_env_m, table_center_env_m, table_size_m in zip(
            "xy", self.config.region_center_env_m, (context.x_range_m, context.y_range_m),
            context.table.position_m[:2], context.table.size_m[:2], strict=True,
        ):
            lower_env_m = max(bounds_env_m[0], table_center_env_m-table_size_m/2)
            upper_env_m = min(bounds_env_m[1], table_center_env_m+table_size_m/2)
            if not lower_env_m+self.config.region_radius_m <= center_env_m <= upper_env_m-self.config.region_radius_m:
                raise ValueError(f"disk must fit inside the tabletop placement area on {axis}")
        for name in ROD_NAMES:
            center_env_m = layout.assets[name].position_m
            separation_m = math.dist(center_env_m[:2], self.config.region_center_env_m)
            if separation_m <= self.config.region_radius_m + math.hypot(*self.metadata[name].size[:2])/2:
                raise ValueError("initial rods must leave the entire placement region clear")

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        return self.instruction.format(target_angle_deg=AnswerUnit.ANGLE.format(layout.parameters["target_angle_deg"]),
                                       angle_tolerance_deg=AnswerUnit.ANGLE.format(self.config.angle_tolerance_deg),
                                       qa_angle_tolerance_deg=AnswerUnit.ANGLE.format(self.config.qa_angle_tolerance_deg))

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        p = layout.parameters
        center_env_m = (p["region_center_x_env_m"], p["region_center_y_env_m"])
        cuboids = []
        labels = []

        def line(start_env_m: tuple[float, float], end_env_m: tuple[float, float],
                 color_rgb: tuple[float, float, float]) -> None:
            yaw_rad = math.atan2(end_env_m[1]-start_env_m[1], end_env_m[0]-start_env_m[0])
            cuboids.append(VisualCuboid(
                ((start_env_m[0]+end_env_m[0])/2, (start_env_m[1]+end_env_m[1])/2, context.table_top_z_m+0.0007),
                (math.dist(start_env_m, end_env_m), 0.003, 0.0008),
                (0.0, 0.0, math.sin(yaw_rad/2), math.cos(yaw_rad/2)), color_rgb,
            ))

        radius_m = p["region_radius_m"]
        for index in range(128):
            endpoints = tuple((center_env_m[0]+radius_m*math.cos(2*math.pi*k/128),
                               center_env_m[1]+radius_m*math.sin(2*math.pi*k/128)) for k in (index, index+1))
            line(*endpoints, (0.05, 0.65, 0.95))
        if self.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED:
            vertices = []
            for index in range(128):
                for radius, angle in ((radius_m+0.004, index), (radius_m+0.085, index),
                                      (radius_m+0.085, index+1), (radius_m+0.004, index+1)):
                    vertices.append((radius*math.cos(2*math.pi*angle/128),
                                     radius*math.sin(2*math.pi*angle/128), 0.0))
            labels.append(VisualMesh(
                (*center_env_m, context.table_top_z_m+0.0003), tuple(vertices),
                (4,)*128, tuple(range(512)), (0.94, 0.94, 0.94),
            ))
            for angle_deg in range(360):
                angle_rad = math.radians(angle_deg)
                tick_length_m = 0.020 if angle_deg % 30 == 0 else 0.012 if angle_deg % 5 == 0 else 0.006
                midpoint_radius_m = radius_m+0.008+tick_length_m/2
                cuboids.append(VisualCuboid(
                    (center_env_m[0]+midpoint_radius_m*math.cos(angle_rad),
                     center_env_m[1]+midpoint_radius_m*math.sin(angle_rad), context.table_top_z_m+0.001),
                    (tick_length_m, 0.002 if angle_deg % 5 == 0 else 0.001, 0.0006),
                    (0.0, 0.0, math.sin(angle_rad/2), math.cos(angle_rad/2)), (0.02, 0.02, 0.02),
                ))
                if angle_deg % 30 == 0:
                    labels.append(scale_label(f'{angle_deg}°',
                        (center_env_m[0]+(radius_m+0.055)*math.cos(angle_rad),
                         center_env_m[1]+(radius_m+0.055)*math.sin(angle_rad), context.table_top_z_m+0.0015),
                        height_m=0.018))
            for text, dx, dy in (('+X', 1.0, 0.0), ('+Y', 0.0, 1.0)):
                labels.append(scale_label(text,
                    (center_env_m[0]+(radius_m+0.105)*dx,
                     center_env_m[1]+(radius_m+0.105)*dy, context.table_top_z_m+0.0015), height_m=0.016))
        return TaskVisuals(cuboids=tuple(cuboids), meshes=tuple(labels))
