"""Convert Isaac policy tensors into robot and camera observations."""

from collections.abc import Mapping

import numpy as np
from torch import Tensor

from robometricx.config.models.robot import RobotConfig
from robometricx.config.models.scene import SceneConfig
from robometricx.runtime.agent import AgentObservation, ArmObservation, EefActionSpec
from robometricx.skills.geometry import compose_pose
from robometricx.skills.models import Pose

from .robot_geometry import resolve_tcp_pose_ee_body, robot_reach_m


class EefObservationAdapter:
    def __init__(self, robot: RobotConfig, camera_map: Mapping[str, str]) -> None:
        self._gripper_joint_names = robot.gripper.joint_names
        self._camera_map = camera_map
        self._tcp_pose_ee_body = resolve_tcp_pose_ee_body(robot)
        self._grasp_pose_tcp = Pose((0.0, 0.0, 0.0), robot.kinematics.grasp_orientation_tcp_xyzw)
        self._gripper_indices = [
            robot.gripper.joint_names.index(name) for name in robot.gripper.command_joint_names
        ]
        self._closed = np.asarray([
            robot.gripper.closed_positions[name] for name in robot.gripper.command_joint_names
        ])
        self._gripper_range = np.asarray([
            robot.gripper.open_positions[name] for name in robot.gripper.command_joint_names
        ]) - self._closed

    def read(
        self, observation: Mapping[str, Tensor], instruction: str,
        decision_step: int, remaining_steps: int,
    ) -> AgentObservation:
        arms = {}
        for arm in ("left", "right"):
            ee_body_pose_env_xyzw = observation[f"{arm}_ee_body_pose_env"][0].detach().cpu().tolist()
            ee_body_pose_env = Pose(tuple(ee_body_pose_env_xyzw[:3]), tuple(ee_body_pose_env_xyzw[3:]))
            tcp_pose_env = compose_pose(ee_body_pose_env, self._tcp_pose_ee_body)
            gripper_joint_state = observation[f"{arm}_gripper_joint_pos"][0].detach().cpu().numpy()
            arms[arm] = ArmObservation(
                joint_state=observation[f"{arm}_arm_joint_pos"][0],
                grasp_pose_env=compose_pose(tcp_pose_env, self._grasp_pose_tcp),
                ee_body_pose_env=ee_body_pose_env,
                gripper_open_fraction=float(np.mean(
                    (gripper_joint_state[self._gripper_indices] - self._closed) / self._gripper_range,
                )),
                gripper_joint_positions=dict(zip(
                    self._gripper_joint_names, gripper_joint_state.tolist(), strict=True,
                )),
            )
        images = {}
        for name, source in self._camera_map.items():
            rgb = observation[f"{source}_rgb"][0].detach().cpu().numpy()
            images[name] = np.ascontiguousarray(rgb[..., :3])
        return AgentObservation(images, arms, instruction, decision_step, remaining_steps)


def eef_action_spec(robot: RobotConfig, scene: SceneConfig) -> EefActionSpec:
    return EefActionSpec(
        robot_name=robot.name,
        joint_names=robot.kinematics.arm_joint_names,
        base_positions_env_m={
            arm: (*getattr(robot.robot_mounts, arm).position_xy_m, scene.table_top_z_m)
            for arm in ("left", "right")
        },
        reach_m=robot_reach_m(robot),
        floor_z_env_m=scene.table.position_m[2] - scene.table.size_m[2] / 2,
        table_top_z_env_m=scene.table_top_z_m,
        max_aperture_m=robot.gripper.max_aperture_m,
    )
