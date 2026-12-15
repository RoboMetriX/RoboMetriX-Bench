"""Pure construction of collision scenes for manipulation primitives."""

from dataclasses import asdict

from .context import (
    EmptyTool,
    HeldObject,
    PlanningScene,
    SceneObject,
    SceneSnapshot,
    ToolState,
)
from .models import Arm, Pose


def _scene(
    snapshot: SceneSnapshot, arm: Arm, excluded_objects: tuple[str, ...], tool: ToolState,
    *, check_finger_collision: bool,
) -> PlanningScene:
    other_arm: Arm = "right" if arm == "left" else "left"
    other_robot = snapshot.robot(other_arm)
    return PlanningScene(
        table=snapshot.table,
        camera_stand=snapshot.camera_stand,
        objects=tuple(
            part
            for item in snapshot.objects if item.name not in excluded_objects
            for part in item.collision_parts or (item,)
        ),
        other_arm=other_arm,
        other_joint_state=other_robot.joints,
        other_gripper_joint_positions=other_robot.gripper_joint_positions,
        tool=tool,
        gripper_joint_positions=snapshot.robot(arm).gripper_joint_positions,
        check_finger_collision=check_finger_collision,
    )


def world_scene(snapshot: SceneSnapshot, arm: Arm) -> PlanningScene:
    """Empty tool with collision checks against all scene objects."""
    return _scene(snapshot, arm, (), EmptyTool(), check_finger_collision=True)


def held_object_scene(
    snapshot: SceneSnapshot, arm: Arm, object_name: str, tcp_pose_object: Pose,
) -> PlanningScene:
    return _scene(
        snapshot, arm, (object_name,), HeldObject(snapshot.object(object_name), tcp_pose_object),
        check_finger_collision=True,
    )


def contact_scene(
    snapshot: SceneSnapshot, arm: Arm, object_name: str, *, check_finger_collision: bool,
) -> PlanningScene:
    """Permit contact with the manipulated object; retain every other obstacle.

    The held body is omitted during the final support approach, since intentional
    object/support contact is not a collision-free motion. Grasp approach disables
    finger checks, as does the straight withdrawal after release; placement and
    vertical lift retain them.
    """
    return _scene(
        snapshot, arm, (object_name,), EmptyTool(), check_finger_collision=check_finger_collision,
    )


def planning_scene_fields(scene: PlanningScene) -> dict[str, object]:
    """Describe collision state without copying or serializing mesh arrays."""
    return {
        "table": _object_fields(scene.table),
        "camera_stand": [_object_fields(item) for item in scene.camera_stand],
        "objects": [_object_fields(item) for item in scene.objects],
        "tool": {
            "object": _object_fields(scene.tool.object),
            "tcp_pose_object": asdict(scene.tool.tcp_pose_object),
        } if isinstance(scene.tool, HeldObject) else {},
        "gripper_joint_positions": dict(scene.gripper_joint_positions),
        "check_finger_collision": scene.check_finger_collision,
        "other_arm": scene.other_arm,
        "other_joint_state": scene.other_joint_state.positions.tolist(),
        "other_gripper_joint_positions": dict(scene.other_gripper_joint_positions),
    }


def _object_fields(item: SceneObject) -> dict[str, object]:
    return {
        "name": item.name,
        "pose_env": asdict(item.pose_env),
        "size_m": item.size_m,
        "collision_parts": [_object_fields(part) for part in item.collision_parts],
    }
