"""CuRobo single-segment planning over explicit RoboMetricX scene facts."""

from __future__ import annotations

import itertools
import logging
import math
import xml.etree.ElementTree as ET
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import yaml
from curobo._src.geom.collision.collision_scene import SceneCollision
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Cuboid, Mesh
from curobo.trajectory_optimizer import TrajectoryOptimizerResult
from curobo.types import DeviceCfg, GoalToolPose, ToolPoseCriteria
from curobo.types import JointState as CuroboJointState
from curobo.types import Pose as CuroboPose
from torch import Tensor

from robometricx.config.models.robot import RobotConfig, RobotMountConfig, TcpConfig
from robometricx.config.models.scene import ManipulationConfig, SceneConfig
from robometricx.skills.context import (
    EmptyTool,
    HeldObject,
    JointState,
    JointTrajectory,
    PlanningMesh,
    PlanningScene,
    SceneObject,
)
from robometricx.skills.errors import FailureCode, PlanningError, StartStateError
from robometricx.skills.geometry import (
    compose_pose,
    conjugate_quaternion_xyzw,
    inverse_pose,
    relative_pose,
    rotate_vector_xyzw,
)
from robometricx.skills.models import Arm, Pose
from robometricx.skills.planner import (
    PlanningStage,
)
from robometricx.skills.scene import planning_scene_fields

if TYPE_CHECKING:
    from robometricx.isaaclab.runtime.curobo_visualization import (
        CuroboPlanningVisualizer,
    )

TCP_FRAME = "robometricx_tcp"
LOGGER = logging.getLogger(__name__)


def _curobo_pose_from_pose(pose: Pose, device_cfg: DeviceCfg) -> CuroboPose:
    return CuroboPose.from_list(
        [*pose.position_m, *pose.orientation_xyzw],
        device_cfg=device_cfg,
        q_xyzw=True,
    )


@dataclass(frozen=True, slots=True)
class _CollisionGeometry:
    """Scene obstacles expressed in the active arm's base frame."""

    table: Cuboid
    camera_stand: list[Cuboid]
    objects: list[Cuboid]
    other_robot: list[Cuboid]
    object_meshes: list[Mesh]


class PlanningWorld:
    """Load meshes at their first active pose and reuse their GPU geometry."""

    def __init__(
        self,
        checker: SceneCollision,
        device_cfg: DeviceCfg,
        object_meshes: Mapping[str, PlanningMesh],
    ) -> None:
        self._checker = checker
        self._device_cfg = device_cfg
        self._object_meshes = object_meshes
        self._loaded_meshes: dict[str, Mesh] = {}
        # Arms share the published world and robot state; None precedes publication.
        self.prepared_scene: tuple[
            tuple[object, ...], tuple[object, ...], _CollisionGeometry,
        ] | None = None

    def has_mesh(self, name: str) -> bool:
        return name in self._object_meshes

    def update(
        self,
        cuboids: Sequence[Cuboid],
        object_poses_base: Mapping[str, Pose],
    ) -> list[Mesh]:
        checker = self._checker
        checker.data.cuboids.load_batch(list(cuboids), 0)
        for name, object_pose_base in object_poses_base.items():
            if name in self._loaded_meshes:
                self._loaded_meshes[name].pose = _curobo_pose(
                    object_pose_base.position_m, object_pose_base.orientation_xyzw,
                )
                checker.update_obstacle_pose(
                    name,
                    _curobo_pose_from_pose(object_pose_base, self._device_cfg),
                )
            else:
                geometry = self._object_meshes[name]
                mesh_base = Mesh(
                    name=name,
                    vertices=geometry.vertices_m.tolist(),
                    faces=geometry.faces.reshape(-1).tolist(),
                    pose=_curobo_pose(object_pose_base.position_m, object_pose_base.orientation_xyzw),
                )
                checker.data.add_obstacle(mesh_base)
                self._loaded_meshes[name] = mesh_base
        for name in self._loaded_meshes:
            checker.enable_obstacle(name, name in object_poses_base)
        return [self._loaded_meshes[name] for name in object_poses_base]


class CuroboMotionPlanner:
    """Plan one environment-frame TCP target for one fixed robot mount."""

    def __init__(
        self,
        planner: MotionPlanner,
        mount: RobotMountConfig,
        other_mount: RobotMountConfig,
        tcp: TcpConfig,
        arm: Arm,
        table_top_z_m: float,
        arm_joint_names: tuple[str, ...],
        robot_config: RobotConfig,
        visualizer: CuroboPlanningVisualizer | None,
        world: PlanningWorld,
    ) -> None:
        self._planner = planner
        self._arm: Arm = arm
        self._arm_base_pose_env = Pose(
            (*mount.position_xy_m, table_top_z_m),
            mount.orientation_xyzw,
        )
        self._other_arm_base_pose_env = Pose(
            (*other_mount.position_xy_m, table_top_z_m),
            other_mount.orientation_xyzw,
        )
        self._tcp_pose_parent = Pose(tcp.position_m, tcp.orientation_xyzw)
        self._joint_names = arm_joint_names
        self._finger_link_names = list(robot_config.gripper.finger_body_names)
        self._visualizer = visualizer
        self._world = world
        self._initialize_gripper_transforms(robot_config)
        attached_indices = (
            planner.kinematics.config.kinematics_config.get_sphere_index_from_link_name(
                "attached_object"
            )
        )
        self._attached_sphere_indices = set(attached_indices.cpu().tolist())
        self._sync_gripper(robot_config.gripper.open_positions)

    def _initialize_gripper_transforms(self, robot_config: RobotConfig) -> None:
        """Keep reference transforms for locked prismatic and revolute fingers."""
        kinematics = self._planner.kinematics.config.kinematics_config
        # MotionPlannerCfg.create shares one RobotCfg among all solver rollouts.
        for solver in (self._planner.ik_solver, self._planner.graph_planner):
            if solver.kinematics.config.kinematics_config is not kinematics:
                raise ValueError("CuRobo solvers must share the collision kinematics")
        joints = {
            joint.attrib["name"]: joint
            for joint in ET.parse(robot_config.urdf_path).getroot().findall("joint")
        }
        self._gripper_mimics: dict[str, tuple[str, float, float]] = {}
        self._gripper_transforms: list[tuple[str, int, str, float, Tensor, Tensor]] = []
        for name in robot_config.gripper.joint_names:
            joint = joints[name]
            joint_type = joint.attrib["type"]
            if joint_type not in {"prismatic", "revolute"}:
                raise ValueError(f"unsupported gripper joint type: {joint_type}")
            mimic = joint.find("mimic")
            reference_position = robot_config.initial_joint_positions[name]
            if mimic is not None:
                master = mimic.attrib["joint"]
                multiplier = float(mimic.get("multiplier", "1"))
                offset = float(mimic.get("offset", "0"))
                self._gripper_mimics[name] = (master, multiplier, offset)
                reference_position = (
                    robot_config.initial_joint_positions[master] * multiplier + offset
                )
            link_name = joint.find("child").attrib["link"]
            link_index = kinematics.link_name_to_idx_map[link_name]
            finger_transform_parent = kinematics.fixed_transforms[link_index].clone()
            finger_axis_parent = (
                finger_transform_parent[:, :3]
                @ finger_transform_parent.new_tensor(
                    [float(value) for value in joint.find("axis").attrib["xyz"].split()]
                )
            )
            self._gripper_transforms.append(
                (
                    name, link_index, joint_type, reference_position,
                    finger_transform_parent, finger_axis_parent,
                )
            )

    def _sync_gripper(self, joint_positions: Mapping[str, float]) -> None:
        """Use both measured fingers; open commands derive followers from URDF mimic."""
        kinematics = self._planner.kinematics.config.kinematics_config
        for (
            name,
            link_index,
            joint_type,
            reference_position,
            finger_transform_parent,
            finger_axis_parent,
        ) in self._gripper_transforms:
            if name in joint_positions:
                joint_position = joint_positions[name]
            else:
                master, multiplier, offset = self._gripper_mimics[name]
                joint_position = joint_positions[master] * multiplier + offset
            displacement = joint_position - reference_position
            # In-place updates preserve the buffers captured by CUDA graphs.
            if joint_type == "prismatic":
                kinematics.fixed_transforms[link_index, :, 3].copy_(
                    finger_transform_parent[:, 3] + displacement * finger_axis_parent
                )
            else:
                finger_reference_orientation_parent = finger_transform_parent[:, :3]
                finger_axis_parent_column = finger_axis_parent.unsqueeze(-1)
                finger_orientation_parent = (
                    math.cos(displacement) * finger_reference_orientation_parent
                    + math.sin(displacement)
                    * torch.linalg.cross(
                        finger_axis_parent_column.expand_as(finger_reference_orientation_parent),
                        finger_reference_orientation_parent,
                        dim=0,
                    )
                    + (1.0 - math.cos(displacement))
                    * finger_axis_parent_column
                    @ (finger_axis_parent_column.T @ finger_reference_orientation_parent)
                )
                kinematics.fixed_transforms[link_index, :, :3].copy_(finger_orientation_parent)
        locked_joint_state = kinematics.lock_jointstate
        for index, name in enumerate(locked_joint_state.joint_names):
            locked_joint_state.position[..., index] = joint_positions[name]

    def solve_ik(
        self,
        start: JointState,
        target_tcp_pose_env: Pose,
        scene: PlanningScene,
        stage: PlanningStage,
    ) -> None:
        planning_start = self._planning_start(start.positions, stage)
        with self._planning_scene(scene):
            self._log_planning_state(planning_start, scene, stage)
            result = self._planner.ik_solver.solve_pose(
                self._goal_from_env_pose(target_tcp_pose_env),
                current_state=self._joint_state(planning_start),
                return_seeds=self._planner.ik_solver.config.num_seeds,
            )
        successful_count = int(result.success.count_nonzero().item())
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(
                "%s %s IK successful=%d/%d", self._arm, stage,
                successful_count, result.success.numel(),
                extra={"event": "IK-RESULT", "event_fields": {
                    "arm": self._arm, "stage": stage,
                    "target_tcp_pose_env": asdict(target_tcp_pose_env),
                    "successful_count": successful_count,
                    "candidate_count": result.success.numel(),
                    "position_error_m": result.position_error.tolist(),
                    "orientation_error_rad": result.rotation_error.tolist(),
                    "feasible": result.feasible.tolist(),
                }},
            )
        if successful_count == 0:
            raise PlanningError(
                self._arm, stage, FailureCode.IK_FAILED,
                "IK found no feasible joint configuration",
            )

    def validate_end_state(
        self, joint_state: JointState, scene: PlanningScene, stage: PlanningStage,
    ) -> None:
        """Require the planned endpoint to satisfy the subsequent scene's constraints."""
        with self._planning_scene(scene):
            violations = self._configuration_violations(
                scene, joint_state.positions,
            )
        LOGGER.debug(
            "%s %s end constraints: %s", self._arm, stage, violations,
            extra={"event": "PLAN-VALIDATE", "event_fields": {
                "arm": self._arm, "stage": stage, "violations": violations,
                "joint_state": joint_state.positions.tolist(),
            }},
        )
        if violations:
            raise PlanningError(
                self._arm, stage, FailureCode.END_STATE_INFEASIBLE,
                "end state is infeasible: " + "; ".join(violations),
            )

    def forward_kinematics(self, joint_state: JointState) -> Pose:
        fk = self._planner.compute_kinematics(self._joint_state(joint_state.positions))
        tcp_pose_base = fk.tool_poses.get_link_pose(TCP_FRAME)
        tcp_orientation_base_wxyz = tcp_pose_base.quaternion.reshape(-1).tolist()
        return compose_pose(self._arm_base_pose_env, Pose(
            tuple(tcp_pose_base.position.reshape(-1).tolist()),
            tuple(tcp_orientation_base_wxyz[1:] + tcp_orientation_base_wxyz[:1]),
        ))

    def plan_pose(
        self,
        start: JointState,
        target_tcp_pose_env: Pose,
        scene: PlanningScene,
        stage: PlanningStage,
        linear_axis_env: tuple[float, float, float] | None,
    ) -> JointTrajectory:
        """Normalize contact directions; transit uses None and may reorient."""
        if linear_axis_env is not None:
            linear_axis_norm = math.hypot(*linear_axis_env)
            if not math.isfinite(linear_axis_norm) or linear_axis_norm <= 0.0:
                raise ValueError("linear motion axis must be finite and nonzero")
            linear_axis_env = tuple(
                component_env / linear_axis_norm for component_env in linear_axis_env
            )
        planning_start = self._planning_start(start.positions, stage)
        with self._planning_scene(scene) as collision_obstacles_base:
            self._log_planning_state(planning_start, scene, stage)
            if LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug(
                    "%s %s pose target", self._arm, stage,
                    extra={"event": "PLAN-TARGET", "event_fields": {
                        "arm": self._arm, "stage": stage,
                        "target_tcp_pose_env": asdict(target_tcp_pose_env),
                        "linear_axis_env": linear_axis_env,
                    }},
                )
            self._capture_visualization(
                stage,
                planning_start,
                collision_obstacles_base,
            )
            violations = self._configuration_violations(
                scene, planning_start,
            )
            LOGGER.debug(
                "%s %s start constraints: %s", self._arm, stage, violations,
                extra={"event": "PLAN-CHECK", "event_fields": {
                    "arm": self._arm, "stage": stage, "violations": violations,
                }},
            )
            if violations:
                raise StartStateError(self._arm, stage, violations)
            current = self._joint_state(planning_start)
            try:
                if linear_axis_env is None:
                    result = self._planner.plan_pose(
                        self._goal_from_env_pose(target_tcp_pose_env), current,
                    )
                else:
                    with self._motion_goal(target_tcp_pose_env, linear_axis_env) as goal:
                        result = self._planner.plan_pose(goal, current)
                return self._trajectory(result, stage)
            except PlanningError as error:
                LOGGER.debug(
                    "%s %s rejected: %s", self._arm, stage, error.reason,
                    extra={"event": "PLAN-FAIL", "event_fields": {
                        "arm": self._arm, "stage": stage, "reason": error.reason,
                    }},
                )
                raise
            finally:
                self._planner.update_tool_pose_criteria(
                    {
                        frame: ToolPoseCriteria(device_cfg=self._planner.device_cfg)
                        for frame in self._planner.tool_frames
                    }
                )

    @contextmanager
    def _motion_goal(
        self,
        target_tcp_pose_env: Pose,
        linear_axis_env: tuple[float, float, float],
    ) -> Iterator[GoalToolPose]:
        """Constrain linear motion in a tool frame aligned with the requested axis."""
        motion_axis_tcp = rotate_vector_xyzw(
            conjugate_quaternion_xyzw(target_tcp_pose_env.orientation_xyzw),
            linear_axis_env,
        )
        kinematics = self._planner.kinematics.config.kinematics_config
        tool_index = kinematics.link_name_to_idx_map[TCP_FRAME]
        tcp_transform_parent = kinematics.fixed_transforms[tool_index].clone()
        constraint_axis_x_tcp = tcp_transform_parent.new_tensor(motion_axis_tcp)
        reference_axis_tcp = torch.eye(
            3, device=constraint_axis_x_tcp.device, dtype=constraint_axis_x_tcp.dtype,
        )[constraint_axis_x_tcp.abs().argmin()]
        constraint_axis_y_tcp = torch.linalg.cross(reference_axis_tcp, constraint_axis_x_tcp)
        constraint_axis_y_tcp /= constraint_axis_y_tcp.norm()
        constraint_axis_z_tcp = torch.linalg.cross(constraint_axis_x_tcp, constraint_axis_y_tcp)
        constraint_rotation_tcp = torch.stack(
            (constraint_axis_x_tcp, constraint_axis_y_tcp, constraint_axis_z_tcp), dim=-1,
        )
        constraint_pose_tcp = CuroboPose(
            position=tcp_transform_parent.new_zeros((1, 3)),
            rotation=constraint_rotation_tcp.unsqueeze(0),
        )
        constraint_pose_base = self._curobo_pose(relative_pose(
            self._arm_base_pose_env, target_tcp_pose_env,
        )).multiply(constraint_pose_tcp)
        criteria = ToolPoseCriteria(
            non_terminal_pose_axes_weight_factor=[0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            project_distance_to_goal=True,
            device_cfg=self._planner.device_cfg,
        )
        try:
            # Rotate only the collision-free helper's basis, keeping its TCP origin.
            # In-place updates preserve all solver buffers captured by CUDA graphs.
            kinematics.fixed_transforms[tool_index, :, :3].copy_(
                tcp_transform_parent[:, :3] @ constraint_rotation_tcp,
            )
            self._planner.update_tool_pose_criteria({TCP_FRAME: criteria})
            yield GoalToolPose.from_poses(
                {TCP_FRAME: constraint_pose_base}, ordered_tool_frames=self._planner.tool_frames,
            )
        finally:
            kinematics.fixed_transforms[tool_index].copy_(tcp_transform_parent)

    def _curobo_pose(self, frame_pose_parent: Pose) -> CuroboPose:
        return _curobo_pose_from_pose(frame_pose_parent, self._planner.device_cfg)

    def plan_joints(
        self,
        start: JointState,
        target_joint_state: JointState,
        scene: PlanningScene,
        stage: PlanningStage,
    ) -> JointTrajectory:
        planning_start = self._planning_start(start.positions, stage)
        with self._planning_scene(scene) as collision_obstacles_base:
            self._log_planning_state(planning_start, scene, stage)
            if LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug(
                    "%s %s joint target", self._arm, stage,
                    extra={"event": "PLAN-TARGET", "event_fields": {
                        "arm": self._arm, "stage": stage,
                        "target_joint_state": target_joint_state.positions.tolist(),
                    }},
                )
            self._capture_visualization(
                stage,
                planning_start,
                collision_obstacles_base,
            )
            violations = self._configuration_violations(
                scene, planning_start,
            )
            LOGGER.debug(
                "%s %s start constraints: %s", self._arm, stage, violations,
                extra={"event": "PLAN-CHECK", "event_fields": {
                    "arm": self._arm, "stage": stage, "violations": violations,
                }},
            )
            if violations:
                raise StartStateError(self._arm, stage, violations)
            result = self._planner.plan_cspace(
                self._joint_state(target_joint_state.positions),
                self._joint_state(planning_start),
            )
            return self._trajectory(result, stage)

    def _log_planning_state(
        self, joint_positions: Tensor, scene: PlanningScene, stage: PlanningStage,
    ) -> None:
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(
                "%s %s planning state", self._arm, stage,
                extra={"event": "PLAN-STATE", "event_fields": {
                    "arm": self._arm, "stage": stage,
                    "joint_names": self._joint_names,
                    "start_joint_state": joint_positions.tolist(),
                    "arm_base_pose_env": asdict(self._arm_base_pose_env),
                    **planning_scene_fields(scene),
                }},
            )

    def commit_inspection_stages(
        self,
        stages: tuple[PlanningStage, ...],
    ) -> None:
        if self._visualizer is not None:
            self._visualizer.commit(stages)

    def browse_captured_stages(self) -> None:
        if self._visualizer is not None:
            self._visualizer.browse()

    def _planning_start(self, start: Tensor, stage: str) -> Tensor:
        graph_planner = self._planner.graph_planner
        clipped = start.clamp(
            min=graph_planner.action_bound_lows,
            max=graph_planner.action_bound_highs,
        )
        excess = (start - clipped).abs()
        invalid = excess > 1.0e-5
        if invalid.any().item():
            details = ", ".join(
                f"{name}={float(start[index]):.9g} exceeds limit by "
                f"{float(excess[index]):.9g} rad"
                for index, name in enumerate(self._joint_names)
                if invalid[index].item()
            )
            raise PlanningError(
                self._arm,
                stage,
                FailureCode.START_STATE_INFEASIBLE,
                f"start state is outside joint limits: {details}",
            )
        # B-spline evaluation can round an exact boundary state outside its hard limit.
        roundoff = torch.finfo(clipped.dtype).eps * (
            graph_planner.action_bound_highs - graph_planner.action_bound_lows
        )
        return clipped.clamp(
            min=graph_planner.action_bound_lows + roundoff,
            max=graph_planner.action_bound_highs - roundoff,
        )

    @contextmanager
    def _planning_scene(
        self,
        scene: PlanningScene,
    ) -> Iterator[_CollisionGeometry]:
        """Keep the other arm complete and scope active finger checks to this solve."""
        tool_key = (
            scene.tool.object.name, scene.tool.object.size_m, scene.tool.tcp_pose_object,
        ) if isinstance(scene.tool, HeldObject) else ()
        world_key = (
            self._arm,
            tuple((item.name, item.pose_env, item.size_m) for item in (
                scene.table, *scene.camera_stand, *scene.objects,
            )),
            tuple(scene.other_joint_state.positions.tolist()),
            tuple(sorted(scene.other_gripper_joint_positions.items())),
        )
        robot_key = (
            tuple(sorted(scene.gripper_joint_positions.items())),
            tool_key, scene.check_finger_collision,
        )
        prepared_scene = self._world.prepared_scene
        if prepared_scene is None or prepared_scene[:2] != (world_key, robot_key):
            self._world.prepared_scene = None
            if prepared_scene is None or prepared_scene[0] != world_key:
                obstacles = self._sync_world(scene)
                LOGGER.debug(
                    "%s published collision world", self._arm,
                    extra={"event": "PLAN-SCENE", "event_fields": {"arm": self._arm}},
                )
            else:
                obstacles = prepared_scene[2]
            self._sync_gripper(scene.gripper_joint_positions)
            self._sync_tool(scene)
            self._planner.graph_planner.reset_buffer()
            prepared_scene = (world_key, robot_key, obstacles)
            self._world.prepared_scene = prepared_scene
        try:
            if not scene.check_finger_collision:
                self._planner.disable_link_collision(self._finger_link_names)
            yield prepared_scene[2]
        finally:
            if not scene.check_finger_collision:
                self._planner.enable_link_collision(self._finger_link_names)

    def _capture_visualization(
        self,
        stage: PlanningStage,
        planning_start: Tensor,
        collision_obstacles_base: _CollisionGeometry,
    ) -> None:
        if self._visualizer is not None:
            active_robot_spheres_base = self._planner.kinematics.get_robot_as_spheres(
                planning_start.unsqueeze(0),
                filter_valid=False,
            )[0]
            self._visualizer.capture(
                stage=stage,
                arm=self._arm,
                active_robot_spheres_base=active_robot_spheres_base,
                attached_sphere_indices=self._attached_sphere_indices,
                arm_base_pose_env=self._arm_base_pose_env,
                table_cuboid_base=collision_obstacles_base.table,
                camera_stand_cuboids_base=collision_obstacles_base.camera_stand,
                object_cuboids_base=collision_obstacles_base.objects,
                other_arm_cuboids_base=collision_obstacles_base.other_robot,
                object_meshes_base=collision_obstacles_base.object_meshes,
            )

    def _sync_world(
        self,
        scene: PlanningScene,
    ) -> _CollisionGeometry:
        """Publish and return the same collision geometry for planning and display."""
        table = self._scene_object_cuboid(scene.table)
        camera_stand = [
            self._scene_object_cuboid(collision_object_env)
            for collision_object_env in scene.camera_stand
        ]
        object_cuboids = []
        object_poses_base: dict[str, Pose] = {}
        for scene_object in scene.objects:
            pose_base = relative_pose(self._arm_base_pose_env, scene_object.pose_env)
            if self._world.has_mesh(scene_object.name):
                object_poses_base[scene_object.name] = pose_base
            else:
                object_cuboids.append(self._scene_object_cuboid(scene_object))
        self._sync_gripper(scene.other_gripper_joint_positions)
        other_robot = self._other_robot_cuboids(scene.other_joint_state)
        object_meshes_base = self._world.update(
            [table, *camera_stand, *object_cuboids, *other_robot],
            object_poses_base,
        )
        return _CollisionGeometry(
            table=table,
            camera_stand=camera_stand,
            objects=object_cuboids,
            other_robot=other_robot,
            object_meshes=object_meshes_base,
        )

    def _configuration_violations(
        self,
        scene: PlanningScene,
        joint_positions: Tensor,
    ) -> tuple[str, ...]:
        """Check the synced world and identify which obstacle group blocks the state."""

        graph_planner = self._planner.graph_planner
        feasible = graph_planner.check_samples_feasibility(joint_positions.unsqueeze(0))
        if feasible.all().item():
            return ()

        below = joint_positions < graph_planner.action_bound_lows
        above = joint_positions > graph_planner.action_bound_highs
        outside = below | above
        if outside.any().item():
            details = ", ".join(
                f"{name}={float(joint_positions[index]):.9g} not in "
                f"[{float(graph_planner.action_bound_lows[index]):.9g}, "
                f"{float(graph_planner.action_bound_highs[index]):.9g}]"
                for index, name in enumerate(self._joint_names)
                if outside[index].item()
            )
            return (f"joint_limits({details})",)

        obstacle_names = self._planner.scene_collision_checker.get_obstacle_names()
        present_names = {
            scene.table.name,
            *(item.name for item in scene.camera_stand),
            *(scene_object.name for scene_object in scene.objects),
            *(name for name in obstacle_names if name.startswith("other_arm/")),
        }
        try:
            self._set_obstacles_enabled(obstacle_names, ())
            feasible = graph_planner.check_samples_feasibility(
                joint_positions.unsqueeze(0)
            )
            if not feasible.all().item():
                return ("self_collision",)

            groups = [
                ("table", [scene.table.name]),
                ("camera_stand", [item.name for item in scene.camera_stand]),
                *(
                    (f"object:{scene_object.name}", [scene_object.name])
                    for scene_object in scene.objects
                ),
                ("other_arm", [
                    name for name in obstacle_names if name.startswith("other_arm/")
                ]),
            ]
            invalid = []
            for name, group in groups:
                self._set_obstacles_enabled(obstacle_names, group)
                feasible = graph_planner.check_samples_feasibility(
                    joint_positions.unsqueeze(0)
                )
                if not feasible.all().item():
                    collision_source = name
                    if isinstance(scene.tool, HeldObject):
                        self._planner.disable_link_collision(["attached_object"])
                        try:
                            robot_feasible = graph_planner.check_samples_feasibility(
                                joint_positions.unsqueeze(0)
                            )
                        finally:
                            # Enabling restores reference radii, not the held geometry.
                            self._sync_tool(scene)
                        prefix = "held_object" if robot_feasible.all().item() else "robot"
                        collision_source = f"{prefix}->{name}"
                    invalid.append(collision_source)
            if not invalid:
                invalid.append("combined_world")
            return tuple(invalid)
        finally:
            self._set_obstacles_enabled(obstacle_names, present_names)

    def _set_obstacles_enabled(
        self,
        obstacle_names: Sequence[str],
        enabled_names: Collection[str],
    ) -> None:
        checker = self._planner.scene_collision_checker
        for name in obstacle_names:
            checker.enable_obstacle(name, name in enabled_names)

    def _sync_tool(self, scene: PlanningScene) -> None:
        if isinstance(scene.tool, EmptyTool):
            self._planner.disable_link_collision(["attached_object"])
            return

        mesh = scene.tool.object.planning_mesh
        cuboid_center_object_m = (
            (0.0, 0.0, 0.0) if mesh is None else tuple(
                float(value) for value in (mesh.vertices_m.min(axis=0) + mesh.vertices_m.max(axis=0)) / 2.0
            )
        )
        object_spheres_object_m = _cuboid_collision_spheres(
            scene.tool.object.size_m,
            cuboid_center_object_m,
            max_spheres=len(self._attached_sphere_indices),
        )
        object_pose_tcp = inverse_pose(scene.tool.tcp_pose_object)
        object_pose_parent = compose_pose(
            self._tcp_pose_parent,
            object_pose_tcp,
        )
        sphere_centers_parent_m = tuple(
            compose_pose(
                object_pose_parent,
                Pose(
                    tuple(float(value) for value in sphere[:3]),
                    (0.0, 0.0, 0.0, 1.0),
                ),
            ).position_m
            for sphere in object_spheres_object_m
        )
        object_spheres_parent_m = self._planner.device_cfg.to_device(
            tuple(
                (*center, float(sphere[3]))
                for center, sphere in zip(
                    sphere_centers_parent_m,
                    object_spheres_object_m,
                    strict=True,
                )
            )
        )
        kinematics = self._planner.kinematics.config.kinematics_config
        # Clear unused reserved slots; writing current positive radii activates them.
        self._planner.disable_link_collision(["attached_object"])
        kinematics.update_link_spheres("attached_object", object_spheres_parent_m)

    def _scene_object_cuboid(self, scene_object: SceneObject) -> Cuboid:
        object_pose_base = relative_pose(
            self._arm_base_pose_env,
            scene_object.pose_env,
        )
        return Cuboid(
            name=scene_object.name,
            pose=_curobo_pose(
                object_pose_base.position_m,
                object_pose_base.orientation_xyzw,
            ),
            dims=list(scene_object.size_m),
        )

    def _other_robot_cuboids(self, joints: JointState) -> list[Cuboid]:
        spheres = self._planner.kinematics.get_robot_as_spheres(
            joints.positions.unsqueeze(0),
            filter_valid=False,
        )[0]
        other_base_pose_base = relative_pose(
            self._arm_base_pose_env,
            self._other_arm_base_pose_env,
        )
        cuboids = []
        for index, sphere in enumerate(spheres):
            radius = float(sphere.radius)
            if index in self._attached_sphere_indices or radius <= 0.0:
                continue
            sphere_pose_base = compose_pose(
                other_base_pose_base,
                Pose(
                    tuple(float(value) for value in sphere.pose[:3]),
                    (0.0, 0.0, 0.0, 1.0),
                ),
            )
            cuboids.append(
                Cuboid(
                    name=f"other_arm/{index:03d}",
                    pose=[*sphere_pose_base.position_m, 1.0, 0.0, 0.0, 0.0],
                    dims=[2.0 * radius, 2.0 * radius, 2.0 * radius],
                )
            )
        return cuboids

    def _goal_from_env_pose(
        self,
        target_tcp_pose_env: Pose,
    ) -> GoalToolPose:
        tcp_pose_base = relative_pose(
            self._arm_base_pose_env,
            target_tcp_pose_env,
        )
        return GoalToolPose.from_poses(
            {TCP_FRAME: self._curobo_pose(tcp_pose_base)},
            ordered_tool_frames=self._planner.tool_frames,
        )

    def _joint_state(self, positions: Tensor) -> CuroboJointState:
        return CuroboJointState.from_position(
            positions.unsqueeze(0),
            joint_names=list(self._joint_names),
        )

    def _trajectory(
        self,
        result: TrajectoryOptimizerResult | None,
        stage: str,
    ) -> JointTrajectory:
        """Convert a plan; None means planning produced no trajectory optimizer result."""
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(
                "%s %s trajectory result", self._arm, stage,
                extra={"event": "TRAJ-RESULT", "event_fields": {
                    "arm": self._arm, "stage": stage,
                    "result_available": result is not None,
                    "success_available": result is not None and result.success is not None,
                    "successful_count": (
                        int(result.success.count_nonzero().item())
                        if result is not None and result.success is not None else 0
                    ),
                    "candidate_count": (
                        result.success.numel()
                        if result is not None and result.success is not None else 0
                    ),
                }},
            )
        if result is None:
            raise PlanningError(
                self._arm,
                stage,
                FailureCode.PLANNER_NO_RESULT,
                "No trajectory optimization result; failure stage unavailable",
            )
        if result.success is None:
            raise PlanningError(
                self._arm,
                stage,
                FailureCode.PLANNER_NO_RESULT,
                "Trajectory optimization result has no success status",
            )
        successful_count = int(result.success.count_nonzero().item())
        if successful_count == 0:
            raise PlanningError(
                self._arm,
                stage,
                FailureCode.PLANNER_NO_SUCCESSFUL_TRAJECTORY,
                "Path planning failed; latest optimization has "
                f"{successful_count}/{result.success.numel()} successful trajectories; "
                "attempt history unavailable",
            )
        interpolated = result.get_interpolated_plan()
        indices = tuple(interpolated.joint_names.index(name) for name in self._joint_names)
        positions = (
            interpolated.position.reshape(
                -1,
                interpolated.position.shape[-1],
            )[:, indices]
        )
        return JointTrajectory(positions[1:])


def build_curobo_motion_planners(
    *,
    robot_config: RobotConfig,
    scene_config: SceneConfig,
    scene_cuboid_count: int,
    object_meshes: Mapping[str, PlanningMesh],
    device: str,
    dtype: torch.dtype,
    interpolation_dt_s: float,
    visualize: bool,
    env_origin_world_m: tuple[float, float, float],
) -> Mapping[Arm, CuroboMotionPlanner]:
    """Reserve all scene obstacles; both arms share one sequential backend."""

    visualizer = None
    if visualize:
        from robometricx.isaaclab.runtime.curobo_visualization import (
            CuroboPlanningVisualizer,
        )

        visualizer = CuroboPlanningVisualizer(env_origin_world_m)
    backend = _build_backend(
        robot_config,
        scene_config.manipulation,
        scene_cuboid_count=scene_cuboid_count,
        scene_mesh_count=len(object_meshes),
        device=device,
        dtype=dtype,
        interpolation_dt_s=interpolation_dt_s,
    )
    world = PlanningWorld(backend.scene_collision_checker, backend.device_cfg, object_meshes)
    joint_names = tuple(robot_config.kinematics.arm_joint_names)
    mounts = robot_config.robot_mounts
    return {
        arm: CuroboMotionPlanner(
            backend,
            mount,
            other_mount,
            robot_config.kinematics.tcp,
            arm,
            scene_config.table_top_z_m,
            joint_names,
            robot_config,
            visualizer,
            world,
        )
        for arm, mount, other_mount in (
            ("left", mounts.left, mounts.right),
            ("right", mounts.right, mounts.left),
        )
    }


def _build_backend(
    robot_config: RobotConfig,
    manipulation: ManipulationConfig,
    *,
    scene_cuboid_count: int,
    scene_mesh_count: int,
    device: str,
    dtype: torch.dtype,
    interpolation_dt_s: float,
) -> MotionPlanner:
    device_cfg = DeviceCfg(device=device, dtype=dtype)
    collision_robot_config = _load_collision_robot_config(robot_config)
    # Match _other_robot_cuboids: exclude attachment slots and invalid spheres.
    other_robot_cuboid_count = sum(
        sphere["radius"] > 0.0
        for link_name, spheres in collision_robot_config["kinematics"]["collision_spheres"].items()
        if link_name != "attached_object"
        for sphere in spheres
    )
    cfg = MotionPlannerCfg.create(
        collision_robot_config,
        ik_optimizer_configs=[_ik_optimizer_config(manipulation)],
        device_cfg=device_cfg,
        collision_cache={
            "cuboid": scene_cuboid_count + other_robot_cuboid_count,
            "mesh": scene_mesh_count,
        },
        self_collision_check=True,
        num_ik_seeds=robot_config.ik_seed_count,
        num_trajopt_seeds=4,
        position_tolerance=manipulation.planner_position_tolerance_m,
        orientation_tolerance=manipulation.planner_orientation_tolerance_rad,
        interpolation_dt=interpolation_dt_s,
        interpolation_buffer_size=600,
    )
    return MotionPlanner(cfg)


def _ik_optimizer_config(manipulation: ManipulationConfig) -> dict[str, Any]:
    config = yaml.safe_load(files("curobo").joinpath("content/configs/task/ik/lbfgs_ik.yml").read_text())
    config["rollout"]["cost_cfg"]["cspace_cfg"]["activation_distance"][0] = 0.0
    pose_cost = config["rollout"]["cost_cfg"]["tool_pose_cfg"]
    position_weight = pose_cost["weight"][0]
    tolerance_ratio = manipulation.planner_position_tolerance_m / manipulation.planner_orientation_tolerance_rad
    pose_cost["weight"] = [
        position_weight, 0.5 * position_weight * tolerance_ratio ** 2,
    ]
    return config


def _load_collision_robot_config(robot_config: RobotConfig) -> dict[str, Any]:
    path = Path(robot_config.curobo_config_path).resolve()
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    kinematics = document["kinematics"]
    urdf_path = Path(robot_config.urdf_path).resolve()
    asset_root = Path(kinematics.get("asset_root_path", ""))
    if not asset_root.is_absolute():
        asset_root = (path.parent / asset_root).resolve()
    kinematics["urdf_path"] = str(urdf_path)
    kinematics["asset_root_path"] = str(asset_root)
    kinematics["base_link"] = robot_config.kinematics.base_body

    tcp = robot_config.kinematics.tcp
    kinematics["tool_frames"] = [TCP_FRAME]
    kinematics["extra_links"][TCP_FRAME] = {
        "link_name": TCP_FRAME,
        "parent_link_name": tcp.parent_frame,
        "joint_name": f"{TCP_FRAME}_joint",
        "joint_type": "FIXED",
        "fixed_transform": [
            *tcp.position_m,
            tcp.orientation_xyzw[3],
            *tcp.orientation_xyzw[:3],
        ],
    }

    arm_joints = tuple(robot_config.kinematics.arm_joint_names)
    cspace = kinematics["cspace"]
    cspace["default_joint_position"] = list(
        _urdf_reference_positions(urdf_path, arm_joints)
    )
    kinematics["lock_joints"] = {
        name: robot_config.initial_joint_positions[name]
        for name in robot_config.gripper.command_joint_names
    }
    return document


def _urdf_reference_positions(
    urdf_path: Path,
    joint_names: tuple[str, ...],
) -> tuple[float, ...]:
    root = ET.parse(urdf_path).getroot()
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    references = []
    for joint_name in joint_names:
        joint = joints.get(joint_name)
        limit = None if joint is None else joint.find("limit")
        lower = float(limit.get("lower", "nan"))
        upper = float(limit.get("upper", "nan"))
        references.append((lower + upper) / 2.0)
    return tuple(references)


@cache
def _cuboid_collision_spheres(
    dims: tuple[float, float, float],
    cuboid_center_object_m: tuple[float, float, float],
    *,
    max_spheres: int,
) -> tuple[tuple[float, float, float, float], ...]:
    subdivisions = min(
        (
            counts
            for counts in itertools.product(range(1, max_spheres + 1), repeat=3)
            if math.prod(counts) <= max_spheres
        ),
        key=lambda counts: math.sqrt(
            sum(
                (dimension / count) ** 2
                for dimension, count in zip(dims, counts, strict=True)
            )
        ),
    )
    cell_dims = tuple(
        dimension / count for dimension, count in zip(dims, subdivisions, strict=True)
    )
    radius = min(cell_dims) * 0.45
    axes = [
        tuple(-dimension / 2.0 + cell / 2.0 + index * cell for index in range(count))
        for dimension, cell, count in zip(
            dims,
            cell_dims,
            subdivisions,
            strict=True,
        )
    ]
    bottom_sphere_center_object_z_m = (
        -dims[2] / 2.0 + radius + 0.01
    )
    top_sphere_center_object_z_m = dims[2] / 2.0 - radius
    vertical_count = subdivisions[2]
    if vertical_count == 1:
        axes[2] = (
            (bottom_sphere_center_object_z_m + top_sphere_center_object_z_m) / 2.0,
        )
    else:
        axes[2] = tuple(
            bottom_sphere_center_object_z_m
            + (
                top_sphere_center_object_z_m
                - bottom_sphere_center_object_z_m
            )
            * index
            / (vertical_count - 1)
            for index in range(vertical_count)
        )
    return tuple(
        (
            *(coordinate + offset for coordinate, offset in zip(center, cuboid_center_object_m, strict=True)),
            radius,
        )
        for center in itertools.product(*axes)
    )


def _curobo_pose(
    position_base_m: tuple[float, float, float],
    orientation_base_xyzw: tuple[float, float, float, float],
) -> list[float]:
    return [
        *position_base_m,
        orientation_base_xyzw[3],
        orientation_base_xyzw[0],
        orientation_base_xyzw[1],
        orientation_base_xyzw[2],
    ]


__all__ = ["CuroboMotionPlanner", "PlanningWorld", "build_curobo_motion_planners"]
