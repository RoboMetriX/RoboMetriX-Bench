"""Assemble CuRobo planning and Isaac skill execution."""

from collections.abc import Mapping, Sequence
from contextlib import closing

from robometricx.runtime import (
    BenchmarkScheduler,
    DemoGenerationRunner,
    EpisodeSpec,
    EpisodeState,
)
from robometricx.runtime.demo_generation import ExpertFactory
from robometricx.runtime.scheduler import BenchmarkRunResult
from robometricx.runtime.task_run import TaskRun
from robometricx.skills import (
    CommandExecutor,
    JointState,
    SkillContext,
    SkillMotionPlanner,
    SkillSettings,
)
from robometricx.skills.models import Arm

from .command_adapter import build_command_action_layout
from .curobo_parallel import (
    CuroboPlanningPool,
    QueuedCuroboMotionPlanner,
    QueuedSkillContext,
)
from .curobo_planner import CuroboMotionPlanner, build_curobo_motion_planners
from .environment import RoboMetricXEnv
from .skill_context import IsaacLabSkillContext


def run_skill_episodes(
    env: RoboMetricXEnv,
    run: TaskRun,
    specs: Sequence[EpisodeSpec],
    *,
    expert_factory: ExpertFactory,
    visualize_curobo: bool,
) -> BenchmarkRunResult:
    action_layout = build_command_action_layout(env, robot_config=run.robot)
    arm_base_positions_env_m = {
        arm: (*mount.position_xy_m, run.scene.table_top_z_m)
        for arm, mount in (
            ("left", run.robot.robot_mounts.left),
            ("right", run.robot.robot_mounts.right),
        )
    }
    contexts = [
        IsaacLabSkillContext(env, run.task, run.scene, run.robot, env_id=env_id)
        for env_id in range(env.num_envs)
    ]
    snapshot = contexts[0].snapshot()
    zero_joint_states = {
        arm: JointState(
            snapshot.robot(arm).joints.positions.new_tensor(
                tuple(
                    run.robot.initial_joint_positions[joint_name]
                    for joint_name in run.robot.kinematics.arm_joint_names
                )
            )
        )
        for arm in ("left", "right")
    }
    planning_objects = [
        part
        for obj in snapshot.objects
        for part in (obj.collision_parts or (obj,))
    ]
    scene_cuboid_count = 1 + len(snapshot.camera_stand) + sum(
        1 for obj in planning_objects if obj.planning_mesh is None
    )
    object_meshes = {
        obj.name: obj.planning_mesh
        for obj in planning_objects if obj.planning_mesh is not None
    }

    def build_env_planners(env_id: int) -> Mapping[Arm, CuroboMotionPlanner]:
        return build_curobo_motion_planners(
            robot_config=run.robot,
            scene_config=run.scene,
            scene_cuboid_count=scene_cuboid_count,
            object_meshes=object_meshes,
            device=env.device,
            dtype=env.hold_action().dtype,
            interpolation_dt_s=float(env.step_dt),
            visualize=visualize_curobo,
            env_origin_world_m=tuple(
                float(value) for value in env.scene.env_origins[env_id].tolist()
            ),
        )

    with closing(CuroboPlanningPool(env.num_envs, env.device, build_env_planners)) as pool:
        queued_planners = [
            {
                arm: QueuedCuroboMotionPlanner(planner, pool, env_id)
                for arm, planner in planners.items()
            }
            for env_id, planners in enumerate(pool.planners)
        ]

        def planner_factory(state: EpisodeState) -> SkillMotionPlanner:
            pool.reset_episode(state.env_id)
            return SkillMotionPlanner(
                queued_planners[state.env_id],
                max_attempts=run.scene.manipulation.planner_attempts,
            )

        def context_factory(state: EpisodeState) -> SkillContext:
            return QueuedSkillContext(contexts[state.env_id], pool)

        runner = DemoGenerationRunner(
            env,
            CommandExecutor(env, action_layout),
            expert_factory=expert_factory,
            planner_factory=planner_factory,
            skill_settings=SkillSettings(
                manipulation=run.scene.manipulation,
                arm_base_positions_env_m=arm_base_positions_env_m,
                zero_joint_states=zero_joint_states,
                grasp_geometry_cost=run.task.grasp_geometry_cost,
            ),
            context_factory=context_factory,
            flush_planning=pool.flush,
        )
        result = BenchmarkScheduler(specs).run(runner)
        if visualize_curobo:
            pool.planners[0]["left"].browse_captured_stages()
        return result
