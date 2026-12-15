"""Immutable task-expert requests and geometric targets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypeAlias

Arm: TypeAlias = Literal["left", "right"]
ArmSelection: TypeAlias = Arm | Literal["auto"]


@dataclass(frozen=True, slots=True)
class Pose:
    """Position and orientation in the frame named by ``<subject>_pose_<frame>``.

    For example, ``tcp_pose_object`` expresses the TCP in the object frame;
    ``env`` denotes one environment's local world frame.
    """

    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        values = (*self.position_m, *self.orientation_xyzw)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("pose values must be finite")
        norm = math.sqrt(sum(value * value for value in self.orientation_xyzw))
        if not math.isclose(norm, 1.0, abs_tol=1.0e-6):
            raise ValueError("pose orientation must be a unit quaternion")


@dataclass(frozen=True, slots=True)
class Pick:
    object_name: str
    arm: ArmSelection
    settle_steps: int = 5
    target_object_pose_env: Pose | None = None
    allow_yaw_rotation: bool = True
    target_approach_distance_m: float = 0.0
    lift_height_m: float | None = None


@dataclass(frozen=True, slots=True)
class Transport:
    object_name: str
    arm: ArmSelection
    target_object_pose_env: Pose
    allow_yaw_rotation: bool = True


@dataclass(frozen=True, slots=True)
class Place:
    object_name: str
    arm: ArmSelection
    target_object_pose_env: Pose
    settle_steps: int = 5
    release_settle_steps: int = 5
    allow_yaw_rotation: bool = True


@dataclass(frozen=True, slots=True)
class Insert:
    object_name: str
    arm: ArmSelection
    target_object_pose_env: Pose
    approach_distance_m: float
    allow_yaw_rotation: bool = True
    settle_steps: int = 5
    release_settle_steps: int = 5


@dataclass(frozen=True, slots=True)
class Zero:
    arm: ArmSelection


@dataclass(frozen=True, slots=True)
class Slide:
    object_name: str
    arm: ArmSelection
    target_object_pose_env: Pose
    axis_env: tuple[float, float, float]
    position_tolerance_m: float
    settle_steps: int = 10

    def __post_init__(self) -> None:
        if not math.isclose(math.hypot(*self.axis_env), 1.0, abs_tol=1e-6):
            raise ValueError('Slide axis must be a unit vector in the environment frame')
        if any(not math.isfinite(value) or value <= 0 for value in (
            self.position_tolerance_m, self.settle_steps,
        )):
            raise ValueError('Slide tolerance and settling steps must be positive')


SkillRequest: TypeAlias = Pick | Transport | Place | Insert | Slide | Zero


__all__ = [
    "Arm",
    "ArmSelection",
    "Pick",
    "Place",
    "Insert",
    "Pose",
    "SkillRequest",
    "Slide",
    "Transport",
    "Zero",
]
