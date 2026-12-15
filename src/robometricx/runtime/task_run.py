"""Task and configuration inputs shared by collection and diagnostics."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from robometricx.api import create_env
from robometricx.config.models.environment import EnvironmentConfig
from robometricx.config.models.recording import RecordingConfig
from robometricx.config.models.robot import RobotConfig
from robometricx.config.models.scene import SceneConfig
from robometricx.config.models.simulation import SimulationConfig
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.task import Task
from robometricx.tasks.common.placement import PlacementContext

from .episodes import EpisodeSpec

if TYPE_CHECKING:
    from robometricx.isaaclab.runtime.environment import RoboMetricXEnv


@dataclass(frozen=True, slots=True)
class TaskRun:
    """Resolved inputs for one task, independent of command-line arguments."""

    task: Task
    scene: SceneConfig
    robot: RobotConfig
    simulation: SimulationConfig
    environment: EnvironmentConfig

    def episode_specs(
        self, *, base_seed: int, episodes: int, max_steps: int, layouts: Mapping[int, TaskLayout] | None = None,
    ) -> tuple[EpisodeSpec, ...]:
        context = PlacementContext.from_configs(self.scene, self.robot)
        return tuple(
            EpisodeSpec(
                episode_id=f"demo-seed-{seed}",
                task_id=self.task.task_id,
                seed=seed,
                layout=self.task.generate_layout(context, seed) if layouts is None else layouts[seed],
                max_steps=max_steps,
            )
            for seed in range(base_seed, base_seed + episodes)
        )

    @contextmanager
    def open_environment(
        self,
        specs: Sequence[EpisodeSpec],
        *,
        num_envs: int,
        recording: RecordingConfig | None,
    ) -> Iterator[RoboMetricXEnv]:
        """Own the environment lifetime, including planner/setup failures.

        Collection supplies recording settings; skill and camera diagnostics
        pass None because they do not produce demonstration datasets.
        """
        layouts = tuple(spec.layout for spec in specs[:num_envs])
        env = create_env(
            robot_config=self.robot,
            scene_config=self.scene,
            simulation_config=self.simulation,
            environment_config=self.environment,
            recording_config=recording,
            task=self.task,
            layouts=layouts if len(layouts) == num_envs else (layouts[0],),
            device=self.simulation.device,
            num_envs=num_envs,
        )
        try:
            yield env
        finally:
            env.close()
