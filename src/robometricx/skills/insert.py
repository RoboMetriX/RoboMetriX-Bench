"""Vertical insertion, release and withdrawal of an already staged object."""

from collections.abc import AsyncIterator

from .commands import Hold, SkillCommand
from .manipulation_geometry import placement_tcp_pose_env
from .models import Insert, Pose
from .scene import contact_scene
from .session import SkillSession


async def insert(session: SkillSession, request: Insert) -> AsyncIterator[SkillCommand]:
    object_name = request.object_name
    grasp = session.held_grasp(object_name, request.arm, "before_insert").grasp
    arm = grasp.arm
    target_object_pose_env = Pose(
        request.target_object_pose_env.position_m,
        grasp.object_pose_env.orientation_xyzw if request.allow_yaw_rotation
        else request.target_object_pose_env.orientation_xyzw,
    )
    async for command in session.move_linear(
        arm,
        placement_tcp_pose_env(target_object_pose_env, grasp.tcp_pose_object),
        contact_scene(session.context.snapshot(), arm, object_name, check_finger_collision=True),
        (0.0, 0.0, -1.0),
        "insert",
    ):
        yield command
    yield Hold(steps=request.settle_steps, label="supported")
    async for command in session.release_and_withdraw(
        arm, request.release_settle_steps, request.approach_distance_m,
        (0.0, 0.0, 1.0),
    ):
        yield command


__all__ = ["insert"]
