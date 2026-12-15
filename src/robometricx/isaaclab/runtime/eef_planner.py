"""Cartesian planning adapted from XPolicyLab; see policies/direct_eef/NOTICE."""

from collections.abc import Mapping
from dataclasses import asdict
from functools import cached_property
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from robometricx.config.models.policy import PlanningMode

from robometricx.runtime.agent import (
    AgentObservation, EefCommand, EventSink, MotionRejected, ToolFeedback,
)
from robometricx.runtime.task_run import TaskRun
from robometricx.skills.context import (
    EmptyTool, JointState, JointTrajectory, PlanningMesh, PlanningScene, SceneObject,
)
from robometricx.skills.errors import PlanningError
from robometricx.skills.executor import CommandActionLayout
from robometricx.skills.geometry import compose_pose, inverse_pose
from robometricx.skills.models import Arm, Pose
from robometricx.tasks.common.rigid_object import RigidObjects

from .curobo_planner import CuroboMotionPlanner, build_curobo_motion_planners
from .environment import RoboMetricXEnv
from .robot_geometry import camera_stand_collision_objects_env, resolve_tcp_pose_ee_body

if TYPE_CHECKING:
    from .dual_arm_planner import DualArmMotionPlanner


class EefMotionPlanner:
    def __init__(
        self, env: RoboMetricXEnv, run: TaskRun, layout: CommandActionLayout, emit: EventSink,
        planning_mode: PlanningMode,
    ) -> None:
        robot = run.robot
        self._planning_mode = planning_mode
        if self._planning_mode == "joint":
            from .dual_arm_model import validate_dual_arm_robot

            validate_dual_arm_robot(robot)
        self._robot = robot
        self._scene = run.scene
        self._physics_steps_per_control = int(env.cfg.decimation)
        self._layout = layout
        self._emit = emit
        self._env = env
        self._device = env.device
        self._dtype = env.hold_action().dtype
        self._control_hz = 1.0 / float(env.step_dt)
        self._ee_body_pose_tcp = inverse_pose(resolve_tcp_pose_ee_body(robot))
        self._tcp_pose_grasp = inverse_pose(Pose(
            (0.0, 0.0, 0.0), robot.kinematics.grasp_orientation_tcp_xyzw,
        ))
        self._closed = np.asarray([
            robot.gripper.closed_positions[name] for name in robot.gripper.command_joint_names
        ])
        self._gripper_range = np.asarray([
            robot.gripper.open_positions[name] for name in robot.gripper.command_joint_names
        ]) - self._closed
        gripper_steps = []
        for arm in ("left", "right"):
            asset = env.scene[f"{arm}_robot"]
            joint_ids, _ = asset.find_joints(robot.gripper.command_joint_names, preserve_order=True)
            velocity = asset.data.joint_vel_limits.torch[0, joint_ids].cpu().numpy()
            gripper_steps.append(float(np.min(
                velocity * float(env.step_dt) / np.abs(self._gripper_range),
            )))
        self._gripper_step = min(*gripper_steps, 0.18)
        if not np.isfinite(self._gripper_step) or self._gripper_step <= 0:
            raise ValueError("gripper step limit must be finite and positive")
        self._table = SceneObject(
            "table", Pose(run.scene.table.position_m, (0, 0, 0, 1)), run.scene.table.size_m,
        )
        self._camera_stand = camera_stand_collision_objects_env(run.scene)
        self._fixture_meshes: dict[str, PlanningMesh] = {}
        self._fixture_sizes_m: dict[str, tuple[float, float, float]] = {}
        if isinstance(run.task.objects, RigidObjects):
            for name, asset in run.task.objects.assets.items():
                if asset.kinematic:
                    self._fixture_meshes[name] = run.task.objects.collision_mesh(name)
                    self._fixture_sizes_m[name] = run.task.objects.metadata[name].size
        self._env_origin_world_m = tuple(float(v) for v in env.scene.env_origins[0].tolist())

    @cached_property
    def _planners(self) -> Mapping[Arm, CuroboMotionPlanner]:
        return build_curobo_motion_planners(
            robot_config=self._robot, scene_config=self._scene,
            scene_cuboid_count=1 + len(self._camera_stand), object_meshes=self._fixture_meshes,
            device=self._device, dtype=self._dtype, interpolation_dt_s=1.0 / self._control_hz,
            visualize=False,
            env_origin_world_m=self._env_origin_world_m,
        )

    def _fixture_objects_env(self) -> tuple[SceneObject, ...]:
        objects = []
        for name, size_m in self._fixture_sizes_m.items():
            asset = self._env.scene[name]
            fixture_position_env_m = asset.data.root_pos_w.torch[0] - self._env.scene.env_origins[0]
            fixture_orientation_env_xyzw = asset.data.root_quat_w.torch[0]
            objects.append(SceneObject(
                name,
                Pose(
                    tuple(fixture_position_env_m.detach().cpu().tolist()),
                    tuple(fixture_orientation_env_xyzw.detach().cpu().tolist()),
                ),
                size_m,
            ))
        return tuple(objects)

    def plan(
        self, command: EefCommand, observation: AgentObservation,
        gripper_goals: Mapping[Arm, float],
    ) -> tuple[JointTrajectory, ToolFeedback]:
        if self._planning_mode == "joint":
            self._dual_planner.sync_fixtures(self._fixture_objects_env())
        paths = self._plan_paths(command, observation)
        arm_steps = max((len(path) for path in paths.values()), default=0)
        gripper_steps = max((
            int(np.ceil(abs(target - observation.arms[arm].gripper_open_fraction) / self._gripper_step))
            for arm, target in command.gripper_targets.items()
        ), default=0)
        steps = arm_steps + gripper_steps
        if steps > int(10.0 * self._control_hz):
            raise MotionRejected(ToolFeedback(
                f"Motion needs {steps} control steps; split it into smaller motions.", "invalid",
            ))
        if steps == 0:
            arm_steps = steps = 1
        positions = np.empty((steps, self._layout.action_dim), dtype=np.float32)
        for arm, state in observation.arms.items():
            start, stop = self._layout.arm_range(arm)
            if arm in paths:
                path = paths[arm].detach().cpu().numpy().astype(np.float32, copy=False)
                positions[:, start:stop] = path[np.minimum(np.arange(steps), len(path) - 1)]
            else:
                positions[:, start:stop] = state.joint_state.detach().cpu().numpy()
            gripper = np.full(
                (steps, 1), gripper_goals.get(arm, state.gripper_open_fraction), dtype=np.float32,
            )
            if arm in command.gripper_targets:
                target = command.gripper_targets[arm]
                if self._planning_mode == "joint":
                    if gripper_steps:
                        fractions = np.arange(1, gripper_steps + 1, dtype=np.float32) / gripper_steps
                        gripper[arm_steps:, 0] = state.gripper_open_fraction + fractions * (target - state.gripper_open_fraction)
                else:
                    gripper[arm_steps:] = target
            start, stop = self._layout.gripper_range(arm)
            positions[:, start:stop] = gripper * self._gripper_range + self._closed
        trajectory = JointTrajectory(torch.as_tensor(positions, device=self._device, dtype=self._dtype))
        if self._planning_mode == "joint":
            try:
                validation = self._dual_planner.validate(
                    trajectory, observation, self._layout, self._physics_steps_per_control,
                )
            except MotionRejected as error:
                self._emit("collision_check", status="rejected", reason=str(error))
                raise
            self._emit("collision_check", status="Success", **validation)
        feedback = ToolFeedback(
            f"Accepted: playing {steps} waypoints ({steps / self._control_hz:.1f}s). "
            f"Arm motion: {arm_steps} steps; then gripper: {gripper_steps} steps. "
            "The next observation reports the measured arrival error.",
            "accepted",
        )
        return trajectory, feedback

    @cached_property
    def _dual_planner(self) -> "DualArmMotionPlanner":
        from .dual_arm_planner import DualArmMotionPlanner

        return DualArmMotionPlanner(
            self._robot, self._scene, (self._table, *self._camera_stand), self._fixture_meshes,
            self._device, self._dtype, 1.0 / self._control_hz,
        )

    def _plan_paths(
        self, command: EefCommand, observation: AgentObservation,
    ) -> dict[Arm, torch.Tensor]:
        if self._planning_mode == "joint" and len(command.grasp_targets_env) == 2:
            targets = {arm: compose_pose(pose, self._tcp_pose_grasp)
                       for arm, pose in command.grasp_targets_env.items()}
            self._emit("planning_request", mode="joint", targets_tcp_env={
                arm: asdict(pose) for arm, pose in targets.items()
            }, joint_states={arm: state.joint_state.detach().cpu().tolist()
                             for arm, state in observation.arms.items()})
            started = perf_counter()
            try:
                paths = self._dual_planner.plan(targets, observation)
            except MotionRejected as error:
                elapsed_s = perf_counter() - started
                for arm in targets:
                    self._emit("planning_result", arm=arm, mode="joint", status="rejected",
                               reason=str(error), elapsed_s=elapsed_s)
                raise
            elapsed_s = perf_counter() - started
            for arm, path in paths.items():
                self._emit("planning_result", arm=arm, mode="joint", status="Success",
                           elapsed_s=elapsed_s, joint_path=path.detach().cpu().tolist(),
                           time_step_s=1.0 / self._control_hz)
            return paths
        paths = {}
        for arm, target in command.grasp_targets_env.items():
            try:
                paths[arm] = self._plan_arm(arm, target, observation).positions
            except PlanningError as error:
                raise MotionRejected(ToolFeedback(
                    f"{arm} {error.code}: {error.reason}. Neither arm moved.", "rejected",
                )) from error
        return paths

    def _plan_arm(
        self, arm: Arm, target_grasp_pose_env: Pose, observation: AgentObservation,
    ) -> JointTrajectory:
        target_tcp_pose_env = compose_pose(target_grasp_pose_env, self._tcp_pose_grasp)
        target_flange_pose_env = compose_pose(target_tcp_pose_env, self._ee_body_pose_tcp)
        state = observation.arms[arm]
        other_arm: Arm = "right" if arm == "left" else "left"
        other_state = observation.arms[other_arm]
        scene = PlanningScene(
            table=self._table, camera_stand=self._camera_stand, objects=self._fixture_objects_env(),
            other_arm=other_arm, other_joint_state=JointState(other_state.joint_state),
            other_gripper_joint_positions=other_state.gripper_joint_positions,
            tool=EmptyTool(), gripper_joint_positions=state.gripper_joint_positions,
            check_finger_collision=True,
        )
        self._emit(
            "planning_request", arm=arm,
            joint_state=state.joint_state.detach().cpu().tolist(),
            target_flange_pose_env=asdict(target_flange_pose_env),
            target_tcp_pose_env=asdict(target_tcp_pose_env),
            scene={
                "table": asdict(self._table),
                "camera_stand": [asdict(obj) for obj in self._camera_stand],
                "objects": [
                    {
                        "name": obj.name,
                        "pose_env": asdict(obj.pose_env),
                        "size_m": obj.size_m,
                        "mesh_vertex_count": len(self._fixture_meshes[obj.name].vertices_m),
                        "mesh_triangle_count": len(self._fixture_meshes[obj.name].faces),
                    }
                    for obj in scene.objects
                ],
                "other_arm": other_arm,
                "other_joint_state": other_state.joint_state.detach().cpu().tolist(),
                "gripper_joint_positions": dict(scene.gripper_joint_positions),
            },
        )
        try:
            trajectory = self._planners[arm].plan_pose(
                JointState(state.joint_state), target_tcp_pose_env, scene, "agent_move_eef", None,
            )
        except PlanningError as error:
            self._emit("planning_result", arm=arm, status=error.code, reason=error.reason)
            raise
        self._emit(
            "planning_result", arm=arm, status="Success",
            joint_path=trajectory.positions.detach().cpu().tolist(), time_step_s=1.0 / self._control_hz,
        )
        return trajectory
