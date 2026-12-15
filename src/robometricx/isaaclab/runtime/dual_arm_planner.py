"""Joint TCP planning and final collision validation in the environment frame."""

from __future__ import annotations

import math
import time
from copy import deepcopy
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NoReturn

import torch
from curobo._src.geom.collision.collision_scene import create_scene_collision
from curobo._src.graph_planner.graph_planner_prm import PRMGraphPlanner
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.inverse_kinematics import InverseKinematics
from curobo.trajectory_optimizer import TrajectoryOptimizer
from curobo.scene import Cuboid
from curobo.types import DeviceCfg, GoalToolPose
from curobo.types import JointState as CuroboJointState
from scipy.spatial.transform import Rotation
from torch import Tensor

from robometricx.config.models.robot import RobotConfig
from robometricx.config.models.scene import SceneConfig
from robometricx.runtime.agent import AgentObservation, MotionRejected, ToolFeedback
from robometricx.skills.context import JointTrajectory, PlanningMesh, SceneObject
from robometricx.skills.executor import CommandActionLayout
from robometricx.skills.models import Arm, Pose

from .curobo_planner import TCP_FRAME, PlanningWorld, _curobo_pose_from_pose, _ik_optimizer_config
from .dual_arm_model import ARMS, build_dual_arm_model


class DualArmMotionPlanner:
    def __init__(
        self, robot: RobotConfig, scene: SceneConfig, obstacles: Sequence[SceneObject],
        fixture_meshes: Mapping[str, PlanningMesh],
        device: str, dtype: torch.dtype, interpolation_dt_s: float,
    ) -> None:
        self._directory = TemporaryDirectory(prefix="robometricx-dual-arm-")
        document = build_dual_arm_model(
            robot, scene.table.position_m[2] + scene.table.size_m[2] / 2,
            Path(self._directory.name),
        )
        self.robot_config = document
        self.joint_names = document["kinematics"]["cspace"]["joint_names"]
        self._robot = robot
        self._cuboids = [
            Cuboid(name=obj.name, dims=list(obj.size_m), pose=[
                *obj.pose_env.position_m, obj.pose_env.orientation_xyzw[3],
                *obj.pose_env.orientation_xyzw[:3],
            ]) for obj in obstacles
        ]
        self._fixture_meshes = fixture_meshes
        self._fixture_poses_env: dict[str, Pose] = {}
        device_cfg = DeviceCfg(device=device, dtype=dtype)
        self._config = MotionPlannerCfg.create(
            document, device_cfg=device_cfg,
            ik_optimizer_configs=[_ik_optimizer_config(scene.manipulation)],
            collision_cache={"cuboid": len(obstacles), "mesh": len(fixture_meshes)},
            self_collision_check=True, num_ik_seeds=robot.ik_seed_count,
            num_trajopt_seeds=4,
            position_tolerance=scene.manipulation.planner_position_tolerance_m,
            orientation_tolerance=scene.manipulation.planner_orientation_tolerance_rad,
            interpolation_dt=interpolation_dt_s, interpolation_buffer_size=600,
        )
        self._scene_checker = create_scene_collision(self._config.scene_collision_cfg)
        world = PlanningWorld(self._scene_checker, device_cfg, fixture_meshes)
        world.update(self._cuboids, self._fixture_poses_env)
        self._worlds = [world]
        graph_config = self._config.graph_planner_config
        shared_kinematics = graph_config.rollout_config.transition_model_cfg.robot_config.kinematics.kinematics_config
        # Isolate mutable solver settings while preserving the captured geometry buffers.
        checker_config = deepcopy(graph_config, {id(shared_kinematics): shared_kinematics})
        self._graph = PRMGraphPlanner(checker_config, self._scene_checker)
        self._kinematics = self._graph.kinematics.config.kinematics_config
        self._check_shared_kinematics((self._graph,))
        self._last_grippers: dict[str, float] = {}
        self._fingers = []
        self._mimics = {}
        joints = {joint.get("name"): joint for joint in ET.parse(document["kinematics"]["urdf_path"]).getroot().findall("joint")}
        for arm in ARMS:
            for name in robot.gripper.joint_names:
                full_name = f"{arm}_{name}"
                joint = joints[full_name]
                if joint.get("type") not in {"prismatic", "revolute"}:
                    raise ValueError(f"unsupported gripper joint: {full_name}")
                mimic = joint.find("mimic")
                reference = robot.initial_joint_positions[name]
                if mimic is not None:
                    master = mimic.get("joint")
                    multiplier, offset = float(mimic.get("multiplier", "1")), float(mimic.get("offset", "0"))
                    self._mimics[full_name] = (master, multiplier, offset)
                    reference = document["kinematics"]["lock_joints"][master] * multiplier + offset
                index = self._kinematics.link_name_to_idx_map[joint.find("child").get("link")]
                transform = self._kinematics.fixed_transforms[index].clone()
                axis_node = joint.find("axis")
                axis = transform.new_tensor([float(v) for v in (axis_node.get("xyz") if axis_node is not None else "1 0 0").split()])
                self._fingers.append((full_name, index, joint.get("type"), reference, transform, axis))

    def sync_fixtures(self, fixtures: Sequence[SceneObject]) -> None:
        poses_env = {obj.name: obj.pose_env for obj in fixtures}
        if poses_env != self._fixture_poses_env:
            for world in self._worlds:
                world.update(self._cuboids, poses_env)
            self._fixture_poses_env = poses_env
            self._graph.reset_buffer()
            if "_planner" in self.__dict__:
                self._planner.graph_planner.reset_buffer()

    def _check_shared_kinematics(
        self, solvers: Sequence[InverseKinematics | TrajectoryOptimizer | PRMGraphPlanner],
    ) -> None:
        for solver in solvers:
            if solver.kinematics.config.kinematics_config is not self._kinematics:
                raise ValueError("cuRobo solvers must share collision kinematics")
            for rollout in solver.get_all_rollout_instances():
                if rollout.transition_model.robot_model.config.kinematics_config is not self._kinematics:
                    raise ValueError("cuRobo rollouts must share collision kinematics")

    @cached_property
    def _planner(self) -> MotionPlanner:
        planner = MotionPlanner(self._config)
        world = PlanningWorld(planner.scene_collision_checker, planner.device_cfg, self._fixture_meshes)
        world.update(self._cuboids, self._fixture_poses_env)
        self._check_shared_kinematics((planner.ik_solver, planner.trajopt_solver, planner.graph_planner))
        self._worlds.append(world)
        return planner

    def sync_grippers(self, positions: Mapping[str, float]) -> None:
        positions = dict(positions)
        for name, (master, multiplier, offset) in self._mimics.items():
            if name not in positions:
                positions[name] = positions[master] * multiplier + offset
        if any(not math.isfinite(value) for value in positions.values()):
            self._reject("Gripper positions must be finite")
        if positions == self._last_grippers:
            return
        for name, index, kind, reference, transform, axis in self._fingers:
            displacement = positions[name] - reference
            if kind == "prismatic":
                self._kinematics.fixed_transforms[index, :, 3].copy_(
                    transform[:, 3] + displacement * (transform[:, :3] @ axis),
                )
            else:
                rotation = Rotation.from_rotvec(axis.cpu().numpy() * displacement).as_matrix()
                self._kinematics.fixed_transforms[index, :, :3].copy_(transform[:, :3] @ transform.new_tensor(rotation))
        locked = self._kinematics.lock_jointstate
        for index, name in enumerate(locked.joint_names):
            locked.position[..., index] = positions[name]
        self._graph.reset_buffer()
        if "_planner" in self.__dict__:
            self._planner.graph_planner.reset_buffer()
        self._last_grippers = positions

    def joint_state(self, observation: AgentObservation) -> Tensor:
        values = {f"{arm}_{name}": value for arm in ARMS
                  for name, value in zip(self._robot.kinematics.arm_joint_names, observation.arms[arm].joint_state, strict=True)}
        return torch.stack([values[name] for name in self.joint_names])

    def plan(self, targets_tcp_env: Mapping[Arm, Pose], observation: AgentObservation) -> dict[Arm, Tensor]:
        if set(targets_tcp_env) != set(ARMS):
            raise ValueError("joint planning requires both TCP targets")
        self.sync_grippers({f"{arm}_{name}": value for arm in ARMS
                            for name, value in observation.arms[arm].gripper_joint_positions.items()})
        initial = self.joint_state(observation)
        if not initial.isfinite().all().item() or not self.feasible(initial.unsqueeze(0)).all().item():
            self._reject("Joint planning start state violates joint limits or robot/environment collisions")
        goal = GoalToolPose.from_poses({
            f"{arm}_{TCP_FRAME}": _curobo_pose_from_pose(targets_tcp_env[arm], self._planner.device_cfg)
            for arm in ARMS
        }, ordered_tool_frames=self._planner.tool_frames)
        result = self._planner.plan_pose(goal, CuroboJointState.from_position(initial.unsqueeze(0), joint_names=self.joint_names))
        if result is None:
            self._reject("Joint IK/planning produced no trajectory")
        if result.success is None or not result.success.any().item():
            self._reject("Joint trajectory optimization found no successful trajectory")
        trajectory = result.get_interpolated_plan()
        return self._arm_paths(trajectory, initial)

    def _arm_paths(self, trajectory: CuroboJointState, initial: Tensor) -> dict[Arm, Tensor]:
        names = trajectory.joint_names
        locked_names = set(self._kinematics.lock_jointstate.joint_names)
        if (not names or len(names) != len(set(names))
                or not set(self.joint_names).issubset(names)
                or not set(names).issubset(set(self.joint_names) | locked_names)):
            self._reject(f"Joint trajectory names do not match the combined model: {names}")
        positions = trajectory.position
        if (positions.ndim < 2 or any(size != 1 for size in positions.shape[:-2])
                or positions.shape[-1] != len(names)
                or positions.shape[-2] < 2 or not positions.isfinite().all().item()):
            self._reject("Joint trajectory requires a finite start and at least one execution waypoint")
        positions = positions.reshape(positions.shape[-2], positions.shape[-1])
        locked = self._kinematics.lock_jointstate
        for name in set(names) & locked_names:
            expected = locked.position[..., locked.joint_names.index(name)].reshape(-1)[0]
            if not torch.allclose(positions[:, names.index(name)], expected.expand(len(positions)), atol=1e-6, rtol=0):
                self._reject(f"Joint trajectory changes locked joint {name}")
        positions = positions[:, [names.index(name) for name in self.joint_names]]
        if not torch.allclose(positions[0], initial, atol=1e-5, rtol=0):
            self._reject("Joint trajectory start does not match the measured joint state")
        return {
            arm: positions[1:, [self.joint_names.index(f"{arm}_{name}") for name in self._robot.kinematics.arm_joint_names]]
            for arm in ARMS
        }

    def feasible(self, joint_state: Tensor) -> Tensor:
        return self._graph.check_samples_feasibility(joint_state.contiguous()).reshape(-1)

    def tcp_poses(self, joint_state: Tensor) -> dict[Arm, Pose]:
        state = self._graph.compute_kinematics(CuroboJointState.from_position(joint_state.reshape(1, -1), joint_names=self.joint_names))
        poses = {}
        for arm in ARMS:
            pose = state.tool_poses.get_link_pose(f"{arm}_{TCP_FRAME}")
            quaternion = pose.quaternion.reshape(-1, 4)[0].tolist()
            poses[arm] = Pose(tuple(pose.position.reshape(-1, 3)[0].tolist()), (*quaternion[1:], quaternion[0]))
        return poses

    def validate(
        self, trajectory: JointTrajectory, observation: AgentObservation,
        layout: CommandActionLayout, physics_steps_per_control: int,
    ) -> dict[str, float | int]:
        started = time.perf_counter()
        initial = trajectory.positions.new_empty(layout.action_dim)
        for arm in ARMS:
            start, stop = layout.arm_range(arm)
            initial[start:stop] = observation.arms[arm].joint_state
            start, stop = layout.gripper_range(arm)
            initial[start:stop] = initial.new_tensor([observation.arms[arm].gripper_joint_positions[name]
                                                     for name in self._robot.gripper.command_joint_names])
        waypoints = torch.cat((initial[None], trajectory.positions))
        fractions = torch.arange(physics_steps_per_control, device=waypoints.device, dtype=waypoints.dtype) / physics_steps_per_control
        sampled = torch.lerp(waypoints[:-1, None], waypoints[1:, None], fractions[None, :, None])
        sampled = torch.cat((sampled.flatten(0, 1), waypoints[-1:]))
        gripper_columns = [index for arm in ARMS for index in range(*layout.gripper_range(arm))]
        arm_columns = {f"{arm}_{name}": index for arm in ARMS
                       for name, index in zip(self._robot.kinematics.arm_joint_names, range(*layout.arm_range(arm)), strict=True)}
        joint_state = sampled[:, [arm_columns[name] for name in self.joint_names]]
        if not joint_state.isfinite().all().item():
            self._reject("Execution trajectory contains non-finite joint states")
        measured_grippers = {f"{arm}_{name}": value for arm in ARMS
                             for name, value in observation.arms[arm].gripper_joint_positions.items()}
        self.sync_grippers(measured_grippers)
        try:
            validation = self._validate_samples(sampled, joint_state, gripper_columns)
        finally:
            self.sync_grippers(measured_grippers)
        return {**validation, "elapsed_s": time.perf_counter() - started}

    def _validate_samples(
        self, sampled: Tensor, joint_state: Tensor, gripper_columns: Sequence[int],
    ) -> dict[str, float | int]:
        if not self.feasible(joint_state).all().item():
            self._reject("Execution trajectory collides with the measured gripper configuration")
        measured_spheres = self._graph.compute_kinematics(CuroboJointState.from_position(
            joint_state.contiguous(), joint_names=self.joint_names,
        )).robot_spheres[:, 0].clone()
        grippers, counts = torch.unique_consecutive(sampled[1:, gripper_columns], dim=0, return_counts=True)
        gripper_names = [f"{arm}_{name}" for arm in ARMS for name in self._robot.gripper.command_joint_names]
        offset = 0
        previous_spheres = None
        clearance_m = self._swept_clearance(measured_spheres) if len(measured_spheres) > 1 else float("inf")
        groups = [(sampled[0, gripper_columns].cpu().tolist(), 1),
                  *zip(grippers.cpu().tolist(), counts.cpu().tolist(), strict=True)]
        for values, count in groups:
            if offset:
                self.sync_grippers(dict(zip(gripper_names, values, strict=True)))
            end = offset + count
            if not self.feasible(joint_state[offset:end]).all().item():
                self._reject(f"Execution trajectory violates joint limits or robot/environment collisions near sample {offset}")
            spheres = self._graph.compute_kinematics(CuroboJointState.from_position(
                joint_state[offset:end].contiguous(), joint_names=self.joint_names,
            )).robot_spheres[:, 0].clone()
            if previous_spheres is not None:
                spheres = torch.cat((previous_spheres, spheres))
            if len(spheres) > 1:
                clearance_m = min(clearance_m, self._swept_clearance(spheres))
            previous_spheres = spheres[-1:]
            offset = end
        return {"samples": len(sampled), "measured_gripper_reference_samples": len(measured_spheres),
                "inter_arm_clearance_m": clearance_m}

    def _swept_clearance(self, spheres: Tensor) -> float:
        indices = {}
        for arm in ARMS:
            indices[arm] = [int(index) for link in self.robot_config["kinematics"]["collision_link_names"]
                            if link.startswith(f"{arm}_") and not link.endswith("attached_object")
                            for index in self._kinematics.get_sphere_index_from_link_name(link).cpu().tolist()
                            if spheres[0, int(index), 3] > 0]
        minimum = float("inf")
        for start in range(0, len(spheres) - 1, 16):
            stop = min(start + 16, len(spheres) - 1)
            left = spheres[start:stop, indices["left"]][:, :, None]
            right = spheres[start:stop, indices["right"]][:, None, :]
            left_end = spheres[start + 1:stop + 1, indices["left"]][:, :, None]
            right_end = spheres[start + 1:stop + 1, indices["right"]][:, None, :]
            separation = left[..., :3] - right[..., :3]
            motion = left_end[..., :3] - right_end[..., :3] - separation
            fraction = (-(separation * motion).sum(-1) / motion.square().sum(-1).clamp_min(1e-20)).clamp(0, 1)
            clearance = (separation + fraction[..., None] * motion).norm(dim=-1) - (
                torch.maximum(left[..., 3], left_end[..., 3]) + torch.maximum(right[..., 3], right_end[..., 3]))
            if not clearance.isfinite().all().item() or clearance.min().item() <= 0:
                self._reject("Execution trajectory would collide between the two robots")
            minimum = min(minimum, clearance.min().item())
        return minimum

    @staticmethod
    def _reject(reason: str) -> NoReturn:
        raise MotionRejected(ToolFeedback(f"{reason}. Neither arm moved.", "rejected"))
