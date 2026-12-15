"""Placement, release and withdrawal of an already held object."""

from collections.abc import AsyncIterator

from .commands import Hold, SkillCommand
from .errors import FailureCode, PlanningError
from .manipulation_geometry import (
    placement_tcp_pose_env,
    target_object_orientations_env_xyzw,
)
from .models import Arm, Place, Pose
from .scene import contact_scene
from .session import SkillSession


async def place(session: SkillSession, request: Place) -> AsyncIterator[SkillCommand]:
    object_name = request.object_name
    held = session.held_grasp(object_name, request.arm, "before_place")
    grasp, approach_axis_tcp = held.grasp, held.approach_axis_tcp
    arm = grasp.arm
    remaining_target_object_poses_env = tuple(
        Pose(request.target_object_pose_env.position_m, object_orientation_env_xyzw)
        for object_orientation_env_xyzw in target_object_orientations_env_xyzw(
            request.target_object_pose_env,
            grasp.tcp_pose_object,
            grasp.tcp_pose_env.orientation_xyzw,
            approach_axis_tcp,
            session.settings.arm_base_positions_env_m[arm],
            request.allow_yaw_rotation,
        )
    )
    for attempt in range(session.config.placement_retries + 1):
        try:
            target_object_pose_env = await _select_placement(
                session, arm, object_name, grasp.tcp_pose_object,
                remaining_target_object_poses_env,
            )
            remaining_target_object_poses_env = tuple(
                candidate_object_pose_env
                for candidate_object_pose_env in remaining_target_object_poses_env
                if candidate_object_pose_env != target_object_pose_env
            )
            async for command in session.move_free(
                arm,
                placement_tcp_pose_env(target_object_pose_env, grasp.tcp_pose_object),
                contact_scene(session.context.snapshot(), arm, object_name, check_finger_collision=True),
                "place",
            ):
                yield command
        except PlanningError as error:
            if error.code in {FailureCode.START_STATE_INFEASIBLE, FailureCode.IK_FAILED}:
                raise
            if attempt == session.config.placement_retries or not remaining_target_object_poses_env:
                raise
            session.recovery(error, attempt + 1)
            continue
        break

    yield Hold(steps=request.settle_steps, label="supported")
    async for command in session.release_and_withdraw(
        arm, request.release_settle_steps, session.config.retreat_distance_m,
        (0.0, 0.0, 1.0),
    ):
        yield command


async def _select_placement(
    session: SkillSession,
    arm: Arm,
    object_name: str,
    tcp_pose_object: Pose,
    target_object_poses_env: tuple[Pose, ...],
) -> Pose:
    """Check the ranked contact poses using the measured grasp relation."""
    snapshot = session.context.snapshot()
    for target_object_pose_env in target_object_poses_env:
        try:
            await session.planner.solve_ik(
                arm=arm,
                start=snapshot.robot(arm).joints,
                target=placement_tcp_pose_env(target_object_pose_env, tcp_pose_object),
                scene=contact_scene(snapshot, arm, object_name, check_finger_collision=True),
                stage="select_placement",
            )
        except PlanningError as error:
            if error.code != FailureCode.IK_FAILED:
                raise
            continue
        return target_object_pose_env
    raise PlanningError(
        arm, "select_placement", FailureCode.IK_FAILED,
        "no remaining placement orientation has a reachable contact configuration",
    )


__all__ = ["place"]
