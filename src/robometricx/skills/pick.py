"""Observe, approach, grasp and lift with live-state planning."""

from collections.abc import AsyncIterator

from .commands import Hold, MoveToPose, SetGripper, SkillCommand
from .errors import FailureCode, PlanningError
from .geometry import approach_start_pose, rotate_vector_xyzw
from .grasp_selection import feasible_grasps, grasp_tcp_pose_env, log_candidate, select_arm
from .manipulation_geometry import raised_tcp_pose_env
from .models import Pick
from .scene import contact_scene, held_object_scene, world_scene
from .session import SkillSession


async def pick(session: SkillSession, request: Pick) -> AsyncIterator[SkillCommand]:
    """Select a planned approach, then execute the grasp and lift once."""
    lift_height_m = (
        session.config.lift_height_m if request.lift_height_m is None else request.lift_height_m
    )
    yield Hold(steps=1, label="observe")
    arm = select_arm(session, request.object_name, request.arm)

    selection_failure = PlanningError(
        arm, "select_grasp", FailureCode.IK_FAILED, "no remaining reachable grasp candidate",
    )
    async for selected in feasible_grasps(
        session, request.object_name, arm, request.target_object_pose_env,
        request.allow_yaw_rotation, request.target_approach_distance_m, lift_height_m,
    ):
        target_tcp_pose_env = grasp_tcp_pose_env(session, selected)
        pregrasp_tcp_pose_env = approach_start_pose(
            target_tcp_pose_env, selected.candidate.approach_axis_tcp,
            selected.candidate.approach_distance_m,
        )
        snapshot = session.context.snapshot()
        try:
            trajectory = await session.planner.plan_free(
                arm=arm, start=snapshot.robot(arm).joints, target=pregrasp_tcp_pose_env,
                scene=world_scene(snapshot, arm), stage="pregrasp",
            )
        except PlanningError as error:
            if error.code == FailureCode.START_STATE_INFEASIBLE:
                raise
            log_candidate(selected, error.code, error.stage, error.reason)
            selection_failure = error
            continue
        break
    else:
        raise selection_failure

    yield MoveToPose(arm, pregrasp_tcp_pose_env, trajectory, "pregrasp", "free")
    log_candidate(selected, "SELECTED", "pregrasp", "reachable approach executed")
    target_tcp_pose_env = grasp_tcp_pose_env(session, selected)
    approach_axis_env = rotate_vector_xyzw(
        target_tcp_pose_env.orientation_xyzw, selected.candidate.approach_axis_tcp,
    )
    async for command in session.move_linear(
        arm, target_tcp_pose_env,
        contact_scene(
            session.context.snapshot(), arm, request.object_name, check_finger_collision=False,
        ),
        approach_axis_env, "grasp",
    ):
        yield command

    yield SetGripper(arm, closed=True, label="close")
    yield Hold(steps=request.settle_steps, label="grasped")
    grasp = session.measure_grasp(request.object_name, arm, "after_grasp")
    async for command in session.move_linear(
        arm, raised_tcp_pose_env(grasp.tcp_pose_env, lift_height_m),
        held_object_scene(
            session.context.snapshot(), arm, request.object_name, grasp.tcp_pose_object,
        ),
        (0.0, 0.0, 1.0), "lift",
    ):
        yield command
    yield Hold(steps=request.settle_steps, label="lifted")
    async for command in session.acquire_held_grasp(
        request.object_name, arm, selected.candidate.approach_axis_tcp,
    ):
        yield command


__all__ = ["pick"]
