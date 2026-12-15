"""Return the requested arm to its configured initial joints with its tool."""

from collections.abc import AsyncIterator

from .commands import SkillCommand
from .models import Zero
from .scene import held_object_scene, world_scene
from .session import SkillSession


async def zero(session: SkillSession, request: Zero) -> AsyncIterator[SkillCommand]:
    arm = session.last_manipulated_arm() if request.arm == "auto" else request.arm
    snapshot = session.context.snapshot()
    object_name = session.held_object_name(arm)
    if object_name is None:
        scene = world_scene(snapshot, arm)
    else:
        grasp = session.held_grasp(object_name, arm, "before_zero").grasp
        scene = held_object_scene(snapshot, arm, object_name, grasp.tcp_pose_object)
    async for command in session.move_free(
        arm, session.settings.zero_joint_states[arm], scene, "zero",
    ):
        yield command


__all__ = ["zero"]
