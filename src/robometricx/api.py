"""Public environment assembly API with delayed Isaac Lab imports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from robometricx.config.models.environment import EnvironmentConfig
from robometricx.config.models.recording import RecordingConfig
from robometricx.config.models.robot import RobotConfig
from robometricx.config.models.scene import SceneConfig
from robometricx.config.models.simulation import SimulationConfig
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.task import Task


def create_env(
    *,
    robot_config: RobotConfig,
    scene_config: SceneConfig,
    simulation_config: SimulationConfig,
    environment_config: EnvironmentConfig,
    recording_config: RecordingConfig | None = None,
    task: Task,
    base_seed: int | None = None,
    layouts: Sequence[TaskLayout] | None = None,
    device: str | None = None,
    num_envs: int | None = None,
    env_spacing_m: float | None = None,
) -> Any:
    """Build a task-bound benchmark environment after Isaac Sim has launched."""

    from robometricx.isaaclab.builders.environment import build_environment_cfg
    from robometricx.isaaclab.runtime.environment import RoboMetricXEnv

    cfg = build_environment_cfg(
        robot_config=robot_config,
        scene_config=scene_config,
        simulation_config=simulation_config,
        environment_config=environment_config,
        recording_config=recording_config,
        task=task,
        task_layout_seed=base_seed,
        task_layouts=layouts,
        device=device,
        num_envs=num_envs,
        env_spacing_m=env_spacing_m,
    )
    return RoboMetricXEnv(cfg)


__all__ = ["create_env"]
