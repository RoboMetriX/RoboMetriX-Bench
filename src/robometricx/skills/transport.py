"""Collision-aware transport of an already acquired object."""

from collections.abc import AsyncIterator

from .commands import SkillCommand
from .errors import FailureCode, PlanningError
from .manipulation_geometry import placement_tcp_pose_env, target_object_orientations_env_xyzw
from .models import Pose, Transport
from .scene import held_object_scene
from .session import SkillSession


async def transport(session: SkillSession, request: Transport) -> AsyncIterator[SkillCommand]:
    held = session.held_grasp(request.object_name, request.arm, "before_transport")
    grasp = held.grasp
    arm = grasp.arm
    object_orientations_env_xyzw = target_object_orientations_env_xyzw(
        request.target_object_pose_env,
        grasp.tcp_pose_object,
        grasp.tcp_pose_env.orientation_xyzw,
        held.approach_axis_tcp,
        session.settings.arm_base_positions_env_m[arm],
        request.allow_yaw_rotation,
    )
    for index, object_orientation_env_xyzw in enumerate(object_orientations_env_xyzw):
        target_object_pose_env = Pose(
            request.target_object_pose_env.position_m, object_orientation_env_xyzw,
        )
        try:
            async for command in session.move_free(
                arm,
                placement_tcp_pose_env(target_object_pose_env, grasp.tcp_pose_object),
                held_object_scene(
                    session.context.snapshot(), arm, request.object_name, grasp.tcp_pose_object,
                ),
                "transport",
            ):
                yield command
        except PlanningError as error:
            if error.code == FailureCode.START_STATE_INFEASIBLE or index + 1 == len(
                object_orientations_env_xyzw
            ):
                raise
            session.recovery(error, index + 1)
            continue
        return


__all__ = ["transport"]
