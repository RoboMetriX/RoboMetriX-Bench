"""Live Isaac Lab state and the skill-facing grasp service facade."""

from __future__ import annotations

from dataclasses import replace

from robometricx.config.models.robot import RobotConfig
from robometricx.config.models.scene import SceneConfig
from robometricx.skills.context import (
    GraspCandidate,
    GraspState,
    JointState,
    RobotState,
    SceneObject,
    SceneSnapshot,
)
from robometricx.skills.geometry import compose_pose, inverse_pose, relative_pose
from robometricx.skills.models import Arm, Pose
from robometricx.tasks.common.task import Task
from robometricx.tasks.common.articulated_object import ArticulatedObjects

from .environment import RoboMetricXEnv
from .grasp_candidates import IsaacLabGraspCandidates
from .robot_geometry import (
    camera_position_tcp_m,
    camera_stand_collision_objects_env,
    resolve_tcp_pose_ee_body,
)


class IsaacLabSkillContext:
    """Read robot/object state and delegate candidate acquisition to its service."""

    def __init__(
        self,
        env: RoboMetricXEnv,
        task: Task,
        scene_config: SceneConfig,
        robot_config: RobotConfig,
        *,
        env_id: int,
    ) -> None:
        if env_id < 0 or env_id >= env.num_envs:
            raise ValueError(f"env_id must be in [0, {env.num_envs})")
        self._env = env
        self._env_id = env_id
        self._task = task
        self._link_bindings: dict[str, tuple[str, int]] = {}
        if isinstance(task.objects, ArticulatedObjects):
            self._planning_meshes = {}
            for name, metadata in task.objects.metadata.items():
                articulation = env.scene[name]
                link_meshes = task.objects.link_planning_meshes(name)
                for body_name, mesh in link_meshes.items():
                    body_indices, body_names = articulation.find_bodies(body_name)
                    if body_names != [body_name]:
                        raise ValueError(f'Link {body_name!r} must resolve exactly once in {name!r}')
                    object_name = name if body_name == metadata.moving_body_name else f'{name}/{body_name}'
                    self._link_bindings[object_name] = name, body_indices[0]
                    self._planning_meshes[object_name] = mesh
        else:
            self._planning_meshes = {
                name: task.objects.planning_mesh(
                    name, scene_config.manipulation.collision_mesh_resolution_m,
                )
                for name in task.metadata
            }
        self._object_sizes_m = {
            name: metadata.size for name, metadata in task.metadata.items()
        }
        for name in self._link_bindings:
            vertices_object_m = self._planning_meshes[name].vertices_m
            self._object_sizes_m[name] = tuple(
                float(value) for value in vertices_object_m.max(axis=0) - vertices_object_m.min(axis=0)
            )
        self._contact_object_indices = {name: index for index, name in enumerate(task.assets)}
        self._finger_contact_sensors = {
            arm: tuple(
                env.scene[f"{arm}_finger_{index}_contact"]
                for index in range(len(robot_config.gripper.finger_body_names))
            )
            for arm in ("left", "right")
        }
        self._table = SceneObject(
            "table",
            Pose(scene_config.table.position_m, (0.0, 0.0, 0.0, 1.0)),
            scene_config.table.size_m,
        )
        self._camera_stand = camera_stand_collision_objects_env(scene_config)
        self._tcp_body_indices = {}
        self._arm_joint_indices = {}
        self._gripper_joint_indices = {}
        self._gripper_config = robot_config.gripper
        kinematics = robot_config.kinematics
        self._tcp_pose_ee_body = resolve_tcp_pose_ee_body(robot_config)
        self._camera_position_tcp_m = camera_position_tcp_m(
            robot_config,
            inverse_pose(self._tcp_pose_ee_body),
        )
        for arm in ("left", "right"):
            robot = env.scene[f"{arm}_robot"]
            body_indices, body_names = robot.find_bodies(kinematics.ee_body)
            if len(body_indices) != 1 or body_names != [kinematics.ee_body]:
                raise ValueError(
                    f"{arm} robot EE body {kinematics.ee_body!r} did not "
                    "resolve to exactly one articulation body"
                )
            self._tcp_body_indices[arm] = body_indices[0]
            joint_indices, joint_names = robot.find_joints(
                kinematics.arm_joint_names,
                preserve_order=True,
            )
            if tuple(joint_names) != kinematics.arm_joint_names:
                raise ValueError(f"{arm} robot arm joints do not match its profile")
            self._arm_joint_indices[arm] = joint_indices
            gripper = robot_config.gripper
            gripper_indices, gripper_names = robot.find_joints(
                gripper.joint_names,
                preserve_order=True,
            )
            if tuple(gripper_names) != gripper.joint_names:
                raise ValueError(f"{arm} robot gripper joints do not match its profile")
            self._gripper_joint_indices[arm] = gripper_indices
        self._grasps = IsaacLabGraspCandidates(task, robot_config)

    def snapshot(self) -> SceneSnapshot:
        """Read current robot, static-scene, and task-object geometry."""

        return SceneSnapshot(
            left_robot=self._robot_state("left"),
            right_robot=self._robot_state("right"),
            table=self._table,
            camera_stand=self._camera_stand,
            objects=tuple(
                self._scene_object_env(object_name, size_m)
                for object_name, size_m in self._object_sizes_m.items()
            ),
        )

    def _scene_object_env(self, object_name: str, size_m: tuple[float, float, float]) -> SceneObject:
        scene_object = SceneObject(
            object_name, self._object_pose_env(object_name), size_m,
            planning_mesh=self._planning_meshes[object_name],
        )
        return replace(
            scene_object, collision_parts=self._task.planning_collision_objects(scene_object),
        )

    def grasp_candidates(
        self,
        object_name: str,
        arm: Arm,
    ) -> tuple[GraspCandidate, ...]:
        """Return score-ordered object-frame TCP candidates for one arm."""

        return self._grasps.candidates(object_name, arm)

    def measure_grasp(self, object_name: str, arm: Arm) -> GraspState:
        """Measure the live object-to-TCP relation after gripper settling."""

        aperture_m = self._gripper_aperture_m(arm)
        object_pose_env = self._object_pose_env(object_name)
        tcp_pose_env = self._tcp_pose_env(arm)
        tcp_pose_object = relative_pose(object_pose_env, tcp_pose_env)
        grasp = GraspState(
            object_name,
            arm,
            aperture_m,
            self._finger_contact_forces_n(object_name, arm),
            object_pose_env,
            tcp_pose_env,
            tcp_pose_object,
        )
        return grasp

    def _finger_contact_forces_n(self, object_name: str, arm: Arm) -> tuple[float, float]:
        object_index = self._contact_object_indices[object_name]
        forces_n = []
        for sensor in self._finger_contact_sensors[arm]:
            force_history = sensor.data.force_matrix_w_history
            if force_history is None:
                raise RuntimeError("finger contact sensor requires filtered force history")
            forces_n.append(
                force_history.torch[self._env_id, :, 0, object_index]
                .norm(dim=-1).amin().item()
            )
        return forces_n[0], forces_n[1]

    def _gripper_aperture_m(self, arm: Arm) -> float:
        robot = self._env.scene[f"{arm}_robot"]
        positions = robot.data.joint_pos.torch[
            self._env_id,
            self._gripper_joint_indices[arm],
        ]
        joint_positions = dict(
            zip(
                self._gripper_config.joint_names,
                positions.detach().cpu().tolist(),
                strict=True,
            )
        )
        return self._gripper_config.aperture_m(joint_positions)

    def _robot_state(self, arm: Arm) -> RobotState:
        robot = self._env.scene[f"{arm}_robot"]
        joints = (
            robot.data.joint_pos.torch[
                self._env_id,
                self._arm_joint_indices[arm],
            ]
            .detach()
        )
        return RobotState(
            JointState(joints),
            self._tcp_pose_env(arm),
            self._camera_position_tcp_m,
            dict(
                zip(
                    self._gripper_config.joint_names,
                    robot.data.joint_pos.torch[
                        self._env_id, self._gripper_joint_indices[arm]
                    ].detach().cpu().tolist(),
                    strict=True,
                )
            ),
        )

    def _tcp_pose_env(self, arm: Arm) -> Pose:
        robot = self._env.scene[f"{arm}_robot"]
        body_index = self._tcp_body_indices[arm]
        env_origin = self._env.scene.env_origins[self._env_id]
        ee_body_position_env_m = (
            robot.data.body_pos_w.torch[self._env_id, body_index] - env_origin
        )
        ee_body_orientation_env_xyzw = robot.data.body_quat_w.torch[
            self._env_id, body_index
        ]
        ee_body_pose_env = Pose(
            tuple(ee_body_position_env_m.detach().cpu().tolist()),
            tuple(ee_body_orientation_env_xyzw.detach().cpu().tolist()),
        )
        return compose_pose(ee_body_pose_env, self._tcp_pose_ee_body)

    def _object_pose_env(self, object_name: str) -> Pose:
        if object_name not in self._object_sizes_m:
            raise ValueError(f"unknown task object: {object_name!r}")
        if object_name in self._link_bindings:
            return self._link_pose_env(*self._link_bindings[object_name])
        object_position_env_m = (
            self._env.scene[object_name].data.root_pos_w.torch[self._env_id]
            - self._env.scene.env_origins[self._env_id]
        )
        object_orientation_env_xyzw = self._env.scene[
            object_name
        ].data.root_quat_w.torch[self._env_id]
        return Pose(
            tuple(object_position_env_m.detach().cpu().tolist()),
            tuple(object_orientation_env_xyzw.detach().cpu().tolist()),
        )

    def _link_pose_env(self, asset_name: str, body_index: int) -> Pose:
        articulation = self._env.scene[asset_name]
        object_position_env_m = (
            articulation.data.body_pos_w.torch[self._env_id, body_index]
            - self._env.scene.env_origins[self._env_id]
        )
        object_orientation_env_xyzw = articulation.data.body_quat_w.torch[self._env_id, body_index]
        return Pose(
            tuple(object_position_env_m.detach().cpu().tolist()),
            tuple(object_orientation_env_xyzw.detach().cpu().tolist()),
        )


__all__ = ["IsaacLabSkillContext"]
