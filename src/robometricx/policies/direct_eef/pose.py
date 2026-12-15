"""Cartesian conventions adapted from XPolicyLab; see NOTICE and LICENSE."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from robometricx.skills.geometry import quaternion_xyzw_from_rpy
from robometricx.skills.models import Pose
from robometricx.runtime.agent import EefActionSpec

ARMS = ("left", "right")
POSITION_AXES = ("x", "y", "z")
ANGLE_AXES = ("pitch_deg", "roll_deg", "yaw_deg")
TOP_DOWN_QUAT_WXYZ = (0.5, -0.5, 0.5, 0.5)
ANGLE_BOUNDS = {
    "pitch_deg": (-180.0, 180.0),
    "roll_deg": (-90.0, 90.0),
    "yaw_deg": (-180.0, 180.0),
}
LABELS = tuple(
    f"{arm}_{axis}" for arm in ARMS for axis in (*POSITION_AXES, *ANGLE_AXES, "gripper")
)


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w0, x0, y0, z0 = left
    w1, x1, y1, z1 = right
    return np.asarray(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ]
    )


def quat_to_angles(quaternion: np.ndarray) -> tuple[float, float, float]:
    reference_inverse = np.asarray(TOP_DOWN_QUAT_WXYZ) * (1, -1, -1, -1)
    w, x, y, z = quat_multiply(quaternion / np.linalg.norm(quaternion), reference_inverse)
    matrix = np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    roll = math.asin(float(np.clip(-matrix[2, 0], -1, 1)))
    if abs(math.cos(roll)) > 1e-7:
        pitch = math.atan2(matrix[2, 1], matrix[2, 2])
        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    else:
        yaw = 0.0
        sign = 1.0 if matrix[2, 0] < 0 else -1.0
        pitch = math.atan2(sign * matrix[0, 1], matrix[1, 1])
    return tuple(math.degrees(v) + 0.0 for v in (pitch, roll, yaw))


def pose_to_values(grasp_pose_env: Pose) -> dict[str, float]:
    angles = quat_to_angles(to_wxyz(grasp_pose_env)[3:])
    return dict(zip((*POSITION_AXES, *ANGLE_AXES), (*grasp_pose_env.position_m, *angles), strict=True))


def values_to_pose(values: Mapping[str, float]) -> Pose:
    rotation_xyzw = quaternion_xyzw_from_rpy(
        *(math.radians(values[axis]) for axis in ANGLE_AXES),
    )
    quaternion = quat_multiply(
        np.asarray(rotation_xyzw)[[3, 0, 1, 2]],
        np.asarray(TOP_DOWN_QUAT_WXYZ),
    )
    return from_wxyz(np.asarray([*(values[axis] for axis in POSITION_AXES), *quaternion]))


def orientation_error_deg(left: np.ndarray, right: np.ndarray) -> float:
    dot = abs(float(np.dot(left / np.linalg.norm(left), right / np.linalg.norm(right))))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def from_wxyz(value: np.ndarray) -> Pose:
    return Pose(tuple(float(v) for v in value[:3]), tuple(float(v) for v in value[[4, 5, 6, 3]]))


def to_wxyz(value: Pose) -> np.ndarray:
    x, y, z, w = value.orientation_xyzw
    return np.asarray([*value.position_m, w, x, y, z])


def bounds(spec: EefActionSpec, label: str) -> tuple[float, float]:
    arm, _, axis = label.partition("_")
    if axis == "gripper":
        return (0.0, 1.0)
    if axis in ANGLE_BOUNDS:
        return ANGLE_BOUNDS[axis]
    origin = spec.base_positions_env_m[arm][POSITION_AXES.index(axis)]
    return (
        spec.floor_z_env_m if axis == "z" else origin - spec.reach_m,
        origin + spec.reach_m,
    )


def bounds_text(spec: EefActionSpec) -> str:
    return ", ".join(
        f"{label}: [{low:.4g}, {high:.4g}]"
        for label in LABELS for low, high in (bounds(spec, label),)
    )
