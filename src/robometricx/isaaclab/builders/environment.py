"""Compose configuration and task data into an Isaac Lab EnvCfg."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import MISSING

from isaaclab.app.settings_manager import get_settings_manager
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from pxr import Usd, UsdPhysics

from robometricx.config.models.environment import EnvironmentConfig
from robometricx.config.models.recording import RecordingConfig
from robometricx.config.models.robot import RobotConfig
from robometricx.config.models.scene import SceneConfig
from robometricx.config.models.simulation import SimulationConfig
from robometricx.isaaclab.builders.scene import build_scene_cfg
from robometricx.isaaclab.builders.simulation import build_simulation_cfg
from robometricx.isaaclab.builders.task_assets import (
    build_task_assets,
    build_task_physics_events,
)
from robometricx.isaaclab.managers.actions import (
    ActionsCfg,
    ArmActionMode,
    build_actions_cfg,
)
from robometricx.isaaclab.managers.events import EventsCfg
from robometricx.isaaclab.managers.observations import (
    ObservationsCfg,
    build_observations_cfg,
)
from robometricx.isaaclab.managers.recorders import build_recorders_cfg
from robometricx.isaaclab.mdp.events import ResetTaskLayout
from robometricx.isaaclab.mdp.task_visuals import UpdateTaskVisuals
from robometricx.isaaclab.spawners.uv_cuboid import UvCuboidCfg
from robometricx.tasks.common.evaluation import ObjectContactForces
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.task import EvaluationMode, Task


@configclass
class RoboMetricXEnvCfg(ManagerBasedEnvCfg):
    """Native Isaac Lab configuration used by the RoboMetricX runtime."""

    scene: InteractiveSceneCfg = MISSING
    sim: SimulationCfg = MISSING
    decimation: int = MISSING
    arm_action_mode: ArmActionMode = MISSING
    actions: ActionsCfg = MISSING
    observations: ObservationsCfg = MISSING
    events: EventsCfg = MISSING
    task: Task = MISSING


def build_environment_cfg(
    *,
    robot_config: RobotConfig,
    scene_config: SceneConfig,
    simulation_config: SimulationConfig,
    environment_config: EnvironmentConfig,
    recording_config: RecordingConfig | None = None,
    task: Task,
    task_layout_seed: int | None = None,
    task_layouts: Sequence[TaskLayout] | None = None,
    device: str | None = None,
    num_envs: int | None = None,
    env_spacing_m: float | None = None,
) -> RoboMetricXEnvCfg:
    if (
        not environment_config.enable_cameras
        and recording_config is not None
        and recording_config.record_camera_observations
    ):
        raise ValueError("RGB-D recording requires enable_cameras=True")
    if (task_layout_seed is None) == (task_layouts is None):
        raise ValueError("task requires exactly one of task_layout_seed or task_layouts")
    scene_cfg = build_scene_cfg(
        robot_config=robot_config,
        scene_config=scene_config,
        environment_config=environment_config,
        num_envs=num_envs,
        env_spacing_m=env_spacing_m,
    )
    placement_context = PlacementContext.from_configs(scene_config, robot_config)
    layouts = _prepare_task_layouts(
        task=task,
        context=placement_context,
        num_envs=scene_cfg.num_envs,
        base_seed=task_layout_seed,
        task_layouts=task_layouts,
    )
    asset_cfgs = build_task_assets(task, layouts[0])
    _add_grasp_contact_sensors(
        scene_cfg, robot_config, asset_cfgs, environment_config.control_decimation,
        task,
    )
    _add_task_assets(scene_cfg, asset_cfgs)
    _add_task_contact_sensors(scene_cfg, task, placement_context, environment_config.control_decimation)
    events = EventsCfg(
        task_layout=EventTerm(
            func=ResetTaskLayout,
            mode="reset",
            params={
                "task": task,
                "layouts": layouts,
                "context": placement_context,
            },
        ),
    )
    visuals = task.visuals(placement_context, layouts[0])
    if (
        visuals.cuboids or visuals.meshes or visuals.asset_colors
        or (
            task.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED
            and visuals.assistance_cuboids
        )
    ):
        events.task_visuals = EventTerm(
            func=UpdateTaskVisuals,
            mode="reset",
            params={
                "task": task, "context": placement_context,
            },
        )
    for name, event in build_task_physics_events(task).items():
        setattr(events, name, event)
    evaluator_terms = task.build_evaluator_terms(placement_context)

    observations = build_observations_cfg(
        robot_config=robot_config,
        scene_cfg=scene_cfg,
        evaluator_terms=evaluator_terms,
    )
    cfg = RoboMetricXEnvCfg(
        scene=scene_cfg,
        sim=build_simulation_cfg(simulation_config, device=device),
        decimation=environment_config.control_decimation,
        arm_action_mode=environment_config.arm_action_mode,
        actions=build_actions_cfg(
            robot_config=robot_config,
            arm_action_mode=environment_config.arm_action_mode,
        ),
        observations=observations,
        recorders=build_recorders_cfg(recording_config, observations),
        seed=environment_config.seed,
        num_rerenders_on_reset=environment_config.num_rerenders_on_reset,
        wait_for_textures=environment_config.wait_for_textures,
        events=events,
        task=task,
    )
    cfg.validate()
    _validate_runtime_timing(cfg)
    return cfg


def _add_grasp_contact_sensors(
    scene_cfg: InteractiveSceneCfg,
    robot_config: RobotConfig,
    asset_cfgs: Mapping[str, RigidObjectCfg | ArticulationCfg],
    control_decimation: int,
    task: Task,
) -> None:
    stage = Usd.Stage.Open(robot_config.usd_path)
    robot_prim = stage.GetDefaultPrim()
    finger_body_paths = []
    for body_name in robot_config.gripper.finger_body_names:
        paths = tuple(
            prim.GetPath().MakeRelativePath(robot_prim.GetPath()).pathString
            for prim in Usd.PrimRange(robot_prim)
            if prim.GetName() == body_name and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        )
        if len(paths) != 1:
            raise ValueError(f"finger {body_name!r} must resolve to exactly one rigid body")
        finger_body_paths.append(paths[0])
    # Named leaves otherwise also match same-named visual/collision descendants in PhysX 6.
    get_settings_manager().set_bool("/physics/tensors/recursiveLeafPatternMatch", False)
    # Force histories must include every physics step between skill observations.
    scene_cfg.lazy_sensor_update = False
    for arm in ("left", "right"):
        robot_prim_path = getattr(scene_cfg, f"{arm}_robot").prim_path
        for finger_index, body_path in enumerate(finger_body_paths):
            setattr(
                scene_cfg,
                f"{arm}_finger_{finger_index}_contact",
                ContactSensorCfg(
                    prim_path=f"{robot_prim_path}/{body_path}",
                    update_period=0.0,
                    history_length=control_decimation,
                    filter_prim_paths_expr=[
                        asset.prim_path + ('/' + task.metadata[name].moving_body_name if isinstance(asset, ArticulationCfg) else '')
                        for name, asset in asset_cfgs.items()
                    ],
                ),
            )


def _add_task_assets(
    scene_cfg: InteractiveSceneCfg,
    asset_cfgs: Mapping[str, RigidObjectCfg | ArticulationCfg],
) -> None:
    conflicts = [name for name in asset_cfgs if hasattr(scene_cfg, name)]
    if conflicts:
        raise ValueError(
            "scene_cfg already contains task asset fields: " + ", ".join(conflicts)
        )
    for name, asset_cfg in asset_cfgs.items():
        setattr(scene_cfg, name, asset_cfg)


def _add_task_contact_sensors(
    scene_cfg: InteractiveSceneCfg, task: Task, context: PlacementContext, control_decimation: int,
) -> None:
    for name, source in task.goal.observation_sources(context).items():
        if not isinstance(source, ObjectContactForces):
            continue
        for index, object_name in enumerate(source.object_names):
            asset = getattr(scene_cfg, object_name)
            asset.spawn.activate_contact_sensors = True
            setattr(scene_cfg, f"{name}_{index}_contact", ContactSensorCfg(
                prim_path=asset.prim_path,
                update_period=0.0,
                history_length=control_decimation,
                filter_prim_paths_expr=[_contact_prim_path(getattr(scene_cfg, contact))
                                        for contact in source.contact_names],
            ))


def _contact_prim_path(asset: AssetBaseCfg) -> str:
    match asset:
        case RigidObjectCfg():
            return asset.prim_path
        case AssetBaseCfg(spawn=UvCuboidCfg()):
            return asset.prim_path + "/geometry/mesh"
        case _:
            raise TypeError(f"Unsupported contact partner: {type(asset).__name__}")


def _prepare_task_layouts(
    *,
    task: Task,
    context: PlacementContext,
    num_envs: int,
    base_seed: int | None,
    task_layouts: Sequence[TaskLayout] | None,
) -> tuple[TaskLayout, ...]:
    if task_layouts is None:
        if base_seed is None:
            raise ValueError("base_seed is required when task_layouts is not provided")
        layouts = tuple(
            task.generate_layout(context, base_seed + env_id)
            for env_id in range(num_envs)
        )
    else:
        layouts = tuple(task_layouts)
        if len(layouts) not in {1, num_envs}:
            raise ValueError(
                "task_layouts must contain either one layout or exactly "
                f"num_envs ({num_envs}) layouts; got {len(layouts)}"
            )

    for layout in layouts:
        task.validate_layout(context, layout)
    return layouts * num_envs if len(layouts) == 1 else layouts


def _camera_update_periods(
    scene_cfg: InteractiveSceneCfg,
) -> tuple[tuple[str, float], ...]:
    return tuple(
        (name, value.update_period)
        for name, value in vars(scene_cfg).items()
        if isinstance(value, CameraCfg)
    )


def _validate_runtime_timing(cfg: RoboMetricXEnvCfg) -> None:
    step_dt = cfg.sim.dt * cfg.decimation
    if cfg.sim.render_interval != cfg.decimation:
        raise ValueError(
            "render_interval must equal control_decimation for the synchronous "
            "environment contract; "
            f"got {cfg.sim.render_interval} and {cfg.decimation}"
        )

    mismatched_cameras = [
        f"{name}={period:g}s"
        for name, period in _camera_update_periods(cfg.scene)
        if not math.isclose(period, step_dt, rel_tol=0.0, abs_tol=1.0e-9)
    ]
    if mismatched_cameras:
        raise ValueError(
            "camera update periods must equal the environment step_dt "
            f"({step_dt:g}s); mismatched: {', '.join(mismatched_cameras)}"
        )


__all__ = ["RoboMetricXEnvCfg", "build_environment_cfg"]
