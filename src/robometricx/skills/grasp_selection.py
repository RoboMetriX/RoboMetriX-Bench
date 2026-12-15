"""Grasp candidate ranking and feasibility for manipulation skills."""

import logging
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, replace

from .context import GraspCandidate, JointState, JointTrajectory, SceneSnapshot
from .errors import FailureCode, PlanningError
from .geometry import approach_start_pose, compose_pose, relative_pose, rotate_vector_xyzw
from .manipulation_geometry import (
    camera_side_up_dot,
    parallel_jaw_grasp_poses,
    placement_tcp_pose_env,
    raised_tcp_pose_env,
    target_object_orientations_env_xyzw,
)
from .models import Arm, ArmSelection, Pose, Slide
from .scene import contact_scene, held_object_scene, world_scene
from .session import SkillSession

LOGGER = logging.getLogger(__name__)


def log_candidate(selected: "SelectedGrasp", result: str, stage: str, reason: str) -> None:
    LOGGER.log(
        logging.INFO if result == "SELECTED" else logging.DEBUG,
        "candidate=%d %s at %s", selected.candidate.candidate_id, result, stage,
        extra={"event": "GRASP-CANDIDATE", "event_fields": {
            "object": selected.object_name, "arm": selected.arm,
            "candidate_id": selected.candidate.candidate_id,
            "score": selected.candidate.score, "result": result,
            "stage": stage, "reason": reason,
        }},
    )


@dataclass(frozen=True, slots=True)
class SelectedGrasp:
    object_name: str
    arm: Arm
    candidate: GraspCandidate


def select_arm(session: SkillSession, object_name: str, selection: ArmSelection) -> Arm:
    if selection != "auto":
        return selection
    object_position_env_m = session.context.snapshot().object(object_name).pose_env.position_m
    return min(
        session.settings.arm_base_positions_env_m,
        key=lambda arm: sum(
            (a - b) ** 2 for a, b in zip(
                object_position_env_m, session.settings.arm_base_positions_env_m[arm], strict=True,
            )
        ),
    )


async def _ranked_grasps(
    session: SkillSession, object_name: str, arms: tuple[Arm, ...],
    cost: Callable[[SelectedGrasp], tuple[float, float]],
) -> list[SelectedGrasp]:
    selections = []
    for arm in arms:
        candidates = await session.context.grasp_candidates(object_name, arm)
        selections.extend(SelectedGrasp(object_name, arm, candidate) for candidate in candidates)
    return sorted(selections, key=cost)


def _grasp_variants(
    snapshot: SceneSnapshot, selection: SelectedGrasp,
) -> Iterator[tuple[SelectedGrasp, Pose]]:
    candidate = selection.candidate
    source_object = snapshot.object(selection.object_name)
    for target_tcp_pose_env in sorted(
        parallel_jaw_grasp_poses(source_object.pose_env, candidate),
        key=lambda tcp_pose_env: -camera_side_up_dot(
            tcp_pose_env, snapshot.robot(selection.arm).camera_position_tcp_m,
            candidate.approach_axis_tcp,
        ),
    ):
        tcp_pose_object = relative_pose(source_object.pose_env, target_tcp_pose_env)
        yield replace(
            selection, candidate=replace(candidate, tcp_pose_object=tcp_pose_object),
        ), target_tcp_pose_env


async def feasible_grasps(
    session: SkillSession, object_name: str, arm: Arm,
    target_object_pose_env: Pose | None,
    allow_yaw_rotation: bool,
    target_approach_distance_m: float,
    lift_height_m: float,
) -> AsyncIterator[SelectedGrasp]:
    """Pick-only passes None; composed programs supply their destination for IK screening."""
    snapshot = session.context.snapshot()
    source_object = snapshot.object(object_name)
    robot = snapshot.robot(arm)
    base_position_env_m = session.settings.arm_base_positions_env_m[arm]
    selections = await _ranked_grasps(session, object_name, (arm,), lambda selected: (
        session.settings.grasp_geometry_cost(
            selected.candidate, source_object, base_position_env_m,
        ), -selected.candidate.score,
    ))
    for selection in selections:
        for selected, grasp_tcp_pose_env in _grasp_variants(snapshot, selection):
            candidate = selected.candidate
            if camera_side_up_dot(
                grasp_tcp_pose_env, robot.camera_position_tcp_m, candidate.approach_axis_tcp,
            ) <= 0.0:
                continue
            tcp_pose_object = candidate.tcp_pose_object
            contact = contact_scene(snapshot, arm, object_name, check_finger_collision=False)
            held = replace(
                held_object_scene(snapshot, arm, object_name, tcp_pose_object),
                gripper_joint_positions=candidate.gripper_joint_positions,
            )
            try:
                await session.planner.solve_ik(
                    arm=arm, start=robot.joints, target=grasp_tcp_pose_env,
                    scene=contact, stage="select_grasp",
                )
                await session.planner.solve_ik(
                    arm=arm, start=robot.joints,
                    target=raised_tcp_pose_env(grasp_tcp_pose_env, lift_height_m),
                    scene=held, stage="select_lift",
                )
                if target_object_pose_env is not None:
                    placement_scene = replace(
                        contact, gripper_joint_positions=candidate.gripper_joint_positions,
                        check_finger_collision=True,
                    )
                    for target_object_orientation_env_xyzw in target_object_orientations_env_xyzw(
                        target_object_pose_env, tcp_pose_object,
                        grasp_tcp_pose_env.orientation_xyzw, candidate.approach_axis_tcp,
                        base_position_env_m,
                        allow_yaw_rotation,
                    ):
                        place_tcp_pose_env = placement_tcp_pose_env(
                            Pose(target_object_pose_env.position_m, target_object_orientation_env_xyzw),
                            tcp_pose_object,
                        )
                        try:
                            await session.planner.solve_ik(
                                arm=arm, start=robot.joints, target=place_tcp_pose_env,
                                scene=placement_scene, stage="select_placement",
                            )
                            if target_approach_distance_m > 0:
                                await session.planner.solve_ik(
                                    arm=arm, start=robot.joints,
                                    target=raised_tcp_pose_env(place_tcp_pose_env, target_approach_distance_m),
                                    scene=held, stage="select_insertion_approach",
                                )
                        except PlanningError as error:
                            if error.code != FailureCode.IK_FAILED:
                                raise
                        else:
                            break
                    else:
                        raise PlanningError(
                            arm, "select_placement", FailureCode.IK_FAILED,
                            "no reachable placement orientation for candidate",
                        )
            except PlanningError as error:
                if error.code != FailureCode.IK_FAILED:
                    raise
                log_candidate(selected, error.code, error.stage, error.reason)
                continue
            yield selected


async def select_slide_grasp(
    session: SkillSession, request: Slide,
) -> tuple[SelectedGrasp, Pose, JointTrajectory]:
    snapshot = session.context.snapshot()
    source_object = snapshot.object(request.object_name)
    arms = (request.arm,) if request.arm != "auto" else tuple(session.settings.arm_base_positions_env_m)

    def geometry_cost(selected: SelectedGrasp) -> tuple[float, float]:
        candidate = selected.candidate
        tcp_pose_env = compose_pose(source_object.pose_env, candidate.tcp_pose_object)
        opening_axis_env = rotate_vector_xyzw(tcp_pose_env.orientation_xyzw, (0.0, 1.0, 0.0))
        # Opening forces should couple as little as possible to the free axis.
        axial_opening = sum(a * b for a, b in zip(opening_axis_env, request.axis_env, strict=True))
        return axial_opening ** 2, session.settings.grasp_geometry_cost(
            candidate, source_object, session.settings.arm_base_positions_env_m[selected.arm],
        )

    selections = await _ranked_grasps(session, request.object_name, arms, geometry_cost)
    selection_failure = PlanningError(
        selections[0].arm, "select_slide", FailureCode.IK_FAILED,
        "No reachable grasp and continuous slide path",
    )
    for selection in selections:
        for selected, target_tcp_pose_env in _grasp_variants(snapshot, selection):
            arm, candidate = selected.arm, selected.candidate
            slide_target_tcp_pose_env = compose_pose(request.target_object_pose_env, candidate.tcp_pose_object)
            pregrasp_tcp_pose_env = approach_start_pose(
                target_tcp_pose_env, candidate.approach_axis_tcp, candidate.approach_distance_m,
            )
            contact = contact_scene(snapshot, arm, request.object_name, check_finger_collision=False)
            try:
                await session.planner.solve_ik(
                    arm=arm, start=snapshot.robot(arm).joints, target=target_tcp_pose_env,
                    scene=contact, stage="select_grasp",
                )
                closed_contact = replace(contact, gripper_joint_positions=candidate.gripper_joint_positions)
                await session.planner.solve_ik(
                    arm=arm, start=snapshot.robot(arm).joints,
                    target=slide_target_tcp_pose_env,
                    scene=closed_contact, stage="select_slide_target",
                )
                trajectory = await session.planner.plan_free(
                    arm=arm, start=snapshot.robot(arm).joints, target=pregrasp_tcp_pose_env,
                    scene=world_scene(snapshot, arm), stage="pregrasp",
                )
                approach = await session.planner.plan_linear(
                    arm=arm, start=JointState(trajectory.positions[-1]),
                    target=target_tcp_pose_env, scene=contact, stage="select_approach",
                    axis_env=rotate_vector_xyzw(
                        target_tcp_pose_env.orientation_xyzw, candidate.approach_axis_tcp,
                    ),
                )
                slide_path = await session.planner.plan_linear(
                    arm=arm, start=JointState(approach.positions[-1]),
                    target=slide_target_tcp_pose_env,
                    scene=replace(closed_contact, check_finger_collision=True),
                    stage="select_slide_path", axis_env=request.axis_env,
                )
                await session.planner.plan_linear(
                    arm=arm, start=JointState(slide_path.positions[-1]),
                    target=approach_start_pose(
                        slide_target_tcp_pose_env, candidate.approach_axis_tcp,
                        session.config.retreat_distance_m,
                    ),
                    scene=contact, stage="select_slide_retreat",
                    axis_env=rotate_vector_xyzw(
                        slide_target_tcp_pose_env.orientation_xyzw,
                        tuple(-component for component in candidate.approach_axis_tcp),
                    ),
                )
            except PlanningError as error:
                log_candidate(selected, error.code, error.stage, error.reason)
                selection_failure = error
                continue
            return selected, pregrasp_tcp_pose_env, trajectory
    raise selection_failure


def grasp_tcp_pose_env(session: SkillSession, selected: SelectedGrasp) -> Pose:
    return compose_pose(
        session.context.snapshot().object(selected.object_name).pose_env,
        selected.candidate.tcp_pose_object,
    )
