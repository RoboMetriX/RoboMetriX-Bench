"""Shared plan/execute/observe primitives and grasp ownership."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import asdict, dataclass

from robometricx.config.models.scene import ManipulationConfig

from .commands import Hold, MoveToJoints, MoveToPose, SetGripper, SkillCommand
from .context import (
    GraspCandidate, GraspState, HeldGrasp, JointState, PlanningScene, SceneObject, SkillContext,
)
from .errors import FailureCode, PlanningError, SegmentError, SkillError
from .models import Arm, ArmSelection, Pose
from .planner import SkillMotionPlanner
from .scene import contact_scene, world_scene

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SkillSettings:
    manipulation: ManipulationConfig
    arm_base_positions_env_m: Mapping[Arm, tuple[float, float, float]]
    zero_joint_states: Mapping[Arm, JointState]
    grasp_geometry_cost: Callable[
        [GraspCandidate, SceneObject, tuple[float, float, float]], float,
    ]


class SkillSession:
    def __init__(
        self, context: SkillContext, planner: SkillMotionPlanner, settings: SkillSettings,
    ) -> None:
        self.context = context
        self.planner = planner
        self.settings = settings
        self.config = settings.manipulation
        self._held_grasps: dict[Arm, HeldGrasp] = {}
        # No arm has been selected before the first successful manipulation.
        self._last_manipulated_arm: Arm | None = None

    async def acquire_held_grasp(
        self, object_name: str, arm: Arm, approach_axis_tcp: tuple[float, float, float],
    ) -> AsyncIterator[SkillCommand]:
        for _ in range(self.config.grasp_contact_stability_steps):
            yield Hold(steps=1, label="verify_grasp")
            grasp = self.measure_grasp(object_name, arm, "verify_grasp")
            if not all(
                force_n > self.config.grasp_contact_force_threshold_n
                for force_n in grasp.finger_contact_forces_n
            ):
                raise SegmentError(
                    arm, "verify_grasp", FailureCode.GRASP_FAILED,
                    f"both fingers must maintain contact with {object_name!r}; "
                    f"minimum forces={grasp.finger_contact_forces_n} N, "
                    f"threshold={self.config.grasp_contact_force_threshold_n:g} N",
                )
        self._held_grasps[arm] = HeldGrasp(grasp, approach_axis_tcp)
        self._last_manipulated_arm = arm

    def held_grasp(self, object_name: str, arm: ArmSelection, stage: str) -> HeldGrasp:
        if arm == "auto":
            acquired_arms = [
                acquired_arm for acquired_arm, held in self._held_grasps.items()
                if held.grasp.object_name == object_name
            ]
            if len(acquired_arms) != 1:
                raise SkillError(f"{stage}: {object_name!r} must be acquired by exactly one arm")
            arm = acquired_arms[0]
        if arm not in self._held_grasps or self._held_grasps[arm].grasp.object_name != object_name:
            raise SegmentError(
                arm, stage, FailureCode.GRASP_FAILED,
                f"{object_name!r} has not been acquired by this arm",
            )
        held = self._held_grasps[arm]
        grasp = self.measure_grasp(object_name, arm, stage)
        self._last_manipulated_arm = arm
        return HeldGrasp(grasp, held.approach_axis_tcp)

    def last_manipulated_arm(self) -> Arm:
        if self._last_manipulated_arm is None:
            raise SkillError("Zero('auto') requires a preceding manipulation")
        return self._last_manipulated_arm

    async def release_and_withdraw(
        self, arm: Arm, settle_steps: int, minimum_distance_m: float,
        retreat_axis_env: tuple[float, float, float],
    ) -> AsyncIterator[SkillCommand]:
        """Withdraw until the measured robot state clears the full live scene."""
        yield SetGripper(arm, closed=False, label="release")
        yield Hold(steps=settle_steps, label="released")
        held = self._held_grasps.pop(arm)
        initial_tcp_pose_env = self.context.snapshot().robot(arm).tcp_pose_env
        for index in range(self.config.retreat_attempts):
            snapshot = self.context.snapshot()
            robot_state = snapshot.robot(arm)
            retreat_distance_m = minimum_distance_m + self.config.retreat_step_m * index
            retreat_tcp_pose_env = Pose(
                tuple(source + retreat_distance_m * axis for source, axis in zip(
                    initial_tcp_pose_env.position_m, retreat_axis_env, strict=True,
                )),
                initial_tcp_pose_env.orientation_xyzw,
            )
            try:
                trajectory = await self.planner.plan_linear(
                    arm=arm, start=robot_state.joints, target=retreat_tcp_pose_env,
                    scene=contact_scene(
                        snapshot, arm, held.grasp.object_name, check_finger_collision=False,
                    ),
                    stage="retreat", axis_env=retreat_axis_env,
                )
                await self.planner.validate_end_state(
                    arm=arm, joint_state=JointState(trajectory.positions[-1]),
                    scene=world_scene(snapshot, arm), stage="retreat",
                )
                yield MoveToPose(arm, retreat_tcp_pose_env, trajectory, "retreat", "linear")
                measured_snapshot = self.context.snapshot()
                await self.planner.validate_end_state(
                    arm=arm, joint_state=measured_snapshot.robot(arm).joints,
                    scene=world_scene(measured_snapshot, arm), stage="retreat_actual",
                )
            except PlanningError as error:
                if error.code == FailureCode.START_STATE_INFEASIBLE or index + 1 == self.config.retreat_attempts:
                    raise
                self.recovery(error, index + 1)
                continue
            return

    def held_object_name(self, arm: Arm) -> str | None:
        """Return None for an empty arm, or its acquired object's name."""
        held = self._held_grasps.get(arm)
        return None if held is None else held.grasp.object_name

    async def move_free(
        self, arm: Arm, target: Pose | JointState, scene: PlanningScene, stage: str,
    ) -> AsyncIterator[SkillCommand]:
        """Pose goals move the TCP; joint goals return to safe joints."""
        trajectory = await self.planner.plan_free(
            arm=arm, start=self.context.snapshot().robot(arm).joints,
            target=target, scene=scene, stage=stage,
        )
        if isinstance(target, Pose):
            yield MoveToPose(arm, target, trajectory, stage, "free")
        else:
            yield MoveToJoints(arm, target, trajectory, stage)

    async def move_linear(
        self, arm: Arm, target_tcp_pose_env: Pose, scene: PlanningScene,
        axis_env: tuple[float, float, float], stage: str,
    ) -> AsyncIterator[SkillCommand]:
        trajectory = await self.planner.plan_linear(
            arm=arm, start=self.context.snapshot().robot(arm).joints,
            target=target_tcp_pose_env, scene=scene, axis_env=axis_env, stage=stage,
        )
        yield MoveToPose(arm, target_tcp_pose_env, trajectory, stage, "linear")

    def measure_grasp(self, object_name: str, arm: Arm, stage: str) -> GraspState:
        grasp = self.context.measure_grasp(object_name, arm)
        LOGGER.debug("%s measured grasp", stage, extra={"event": "GRASP-STATE", "event_fields": {
            "arm": arm, "stage": stage, "grasp": asdict(grasp),
        }})
        return grasp

    def recovery(self, error: SegmentError, attempt: int) -> None:
        LOGGER.info(
            "%s recovery=%d %s", error.stage, attempt, error.code,
            extra={"event": "RECOVERY", "event_fields": {
                "arm": error.arm, "stage": error.stage, "result": error.code,
                "reason": error.reason, "recovery_attempt": attempt,
            }},
        )
