"""Grasp a constrained object and translate it along one passive axis."""

import math
from collections.abc import AsyncIterator

from .commands import Hold, MoveToPose, SetGripper, SkillCommand
from .errors import FailureCode, SegmentError
from .geometry import compose_pose, rotate_vector_xyzw
from .grasp_selection import grasp_tcp_pose_env, log_candidate, select_slide_grasp
from .models import Slide
from .scene import contact_scene
from .session import SkillSession


async def slide(session: SkillSession, request: Slide) -> AsyncIterator[SkillCommand]:
    yield Hold(steps=1, label='observe')
    selected, pregrasp_tcp_pose_env, trajectory = await select_slide_grasp(session, request)
    arm = selected.arm
    yield MoveToPose(arm, pregrasp_tcp_pose_env, trajectory, 'pregrasp', 'free')
    log_candidate(selected, 'SELECTED', 'pregrasp', 'Reachable grasp and continuous slide path')
    # Compose again after transit, using the moving link's current transform.
    target_tcp_pose_env = grasp_tcp_pose_env(session, selected)
    snapshot = session.context.snapshot()
    trajectory = await session.planner.plan_linear(
        arm=arm, start=snapshot.robot(arm).joints,
        target=target_tcp_pose_env,
        scene=contact_scene(snapshot, arm, request.object_name, check_finger_collision=False),
        stage='grasp', axis_env=rotate_vector_xyzw(
            target_tcp_pose_env.orientation_xyzw, selected.candidate.approach_axis_tcp,
        ),
    )
    yield MoveToPose(arm, target_tcp_pose_env, trajectory, 'grasp', 'linear')
    yield SetGripper(arm, closed=True, label='close')
    yield Hold(steps=request.settle_steps, label='grasped')
    async for command in session.acquire_held_grasp(
        request.object_name, arm, selected.candidate.approach_axis_tcp,
    ):
        yield command

    grasp = session.held_grasp(request.object_name, arm, 'slide').grasp
    target_tcp_pose_env = compose_pose(request.target_object_pose_env, grasp.tcp_pose_object)
    snapshot = session.context.snapshot()
    trajectory = await session.planner.plan_linear(
        arm=arm, start=snapshot.robot(arm).joints, target=target_tcp_pose_env,
        scene=contact_scene(snapshot, arm, request.object_name, check_finger_collision=True),
        stage='slide', axis_env=request.axis_env,
    )
    yield MoveToPose(arm, target_tcp_pose_env, trajectory, 'slide', 'linear')
    yield Hold(steps=request.settle_steps, label='slide_settled')
    grasp = session.measure_grasp(request.object_name, arm, 'slide_target')
    if not all(
        force > session.config.grasp_contact_force_threshold_n
        for force in grasp.finger_contact_forces_n
    ):
        raise SegmentError(
            arm, 'slide', FailureCode.GRASP_FAILED,
            f'Object contact lost: {grasp.finger_contact_forces_n}',
        )
    if math.dist(grasp.object_pose_env.position_m, request.target_object_pose_env.position_m) > request.position_tolerance_m:
        raise SegmentError(
            arm, 'slide', FailureCode.TARGET_NOT_REACHED, 'Object did not reach the slide target',
        )
    async for command in session.release_and_withdraw(
        arm, request.settle_steps, session.config.retreat_distance_m,
        rotate_vector_xyzw(grasp.tcp_pose_env.orientation_xyzw, tuple(
            -component for component in selected.candidate.approach_axis_tcp
        )),
    ):
        yield command


__all__ = ['slide']
