"""Replay one RoboMetricX HDF5 episode and recompute its task evaluation."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robometricx.cli.simulation import add_task_overrides
from robometricx.config.loader import load_config
from robometricx.config.models.simulation import SimulationConfig
from robometricx.tasks.registry import TASKS, load_task

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
add_task_overrides(parser)
parser.add_argument(
    "--task",
    choices=TASKS,
    default="slide_block",
    help="Task used to rebuild the episode layout and recompute success.",
)
parser.add_argument(
    "--episode-name",
    default=None,
    help="HDF5 group name; omitted only when the dataset has one episode.",
)
parser.add_argument(
    "--scene-config",
    type=Path,
    default=Path("configs/scene/default.yml"),
)
parser.add_argument(
    "--camera-config",
    type=Path,
    default=Path("configs/cameras/d435_smoke.yml"),
)
parser.add_argument(
    "--robot-config",
    type=Path,
    default=Path("configs/robots/franka_panda.yml"),
    help="Robot profile used when recording the episode.",
)
parser.add_argument(
    "--sim-config",
    type=Path,
    default=Path("configs/sim/default.yml"),
)
parser.add_argument(
    "--env-config",
    type=Path,
    default=Path("configs/envs/default.yml"),
)
parser.add_argument(
    "--wait-for-close",
    action="store_true",
    help=(
        "After replay, pause on the final episode state until the Kit window "
        "is closed, for interactive inspection."
    ),
)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("dataset", type=Path)
parser.set_defaults(enable_cameras=True, device=None)
args = parser.parse_args()
if not args.dataset.is_file():
    parser.error(f"dataset does not exist: {args.dataset}")

sim_config = load_config(args.sim_config, SimulationConfig)
if args.device is None:
    args.device = sim_config.device
if args.rendering_mode is None:
    args.rendering_mode = sim_config.render.rendering_mode

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import h5py
from isaaclab.utils.datasets import HDF5DatasetFileHandler

from robometricx.api import create_env
from robometricx.config.models.environment import EnvironmentConfig
from robometricx.config.models.robot import RobotConfig
from robometricx.config.models.scene import SceneConfig
from robometricx.runtime import EpisodeReplayRunner, RecordedEpisode
from robometricx.runtime.replay import recorded_success_verification_mask
from robometricx.tasks.common.placement import PlacementContext


def main() -> int:
    dataset_path = args.dataset.resolve()
    with h5py.File(dataset_path, "r") as dataset:
        episode_names = tuple(dataset["data"])
        if not episode_names:
            raise ValueError("dataset has no episodes")
        episode_name = _resolve_episode_name(episode_names, args.episode_name)
        episode_group = dataset["data"][episode_name]
        if "seed" not in episode_group.attrs:
            raise ValueError("recorded episode has no seed")
        if "success" not in episode_group.attrs:
            raise ValueError("recorded episode has no success result")
        seed = int(episode_group.attrs["seed"])
        recorded_success = bool(episode_group.attrs["success"])
        recorded_steps = int(episode_group.attrs["num_samples"])
        stored_mode = episode_group.get("metadata/evaluation_mode")
        recorded_mode = bytes(stored_mode[0]).decode("utf-8") if stored_mode is not None else None

    scene_config = load_config(
        PROJECT_ROOT / args.scene_config,
        SceneConfig,
        asset_root=PROJECT_ROOT,
    )
    robot_config = load_config(
        PROJECT_ROOT / args.robot_config,
        RobotConfig,
        asset_root=PROJECT_ROOT,
    )
    camera_profile_path = str((PROJECT_ROOT / args.camera_config).resolve())
    scene_config = scene_config.model_copy(
        update={
            "camera": scene_config.camera.model_copy(
                update={"profile_path": camera_profile_path}
            )
        }
    )
    if robot_config.camera is None:
        raise RuntimeError("replay requires mounted robot cameras")
    robot_config = robot_config.model_copy(
        update={
            "camera": robot_config.camera.model_copy(
                update={"profile_path": camera_profile_path}
            )
        }
    )
    environment_config = load_config(args.env_config, EnvironmentConfig)
    task = load_task(
        args.task, project_root=PROJECT_ROOT, asset_root=PROJECT_ROOT,
        config_path=args.task_config, object_set_path=args.object_set,
        evaluation_mode=args.evaluation_mode,
    )
    if recorded_mode is not None and recorded_mode != task.config.evaluation.mode.value:
        raise ValueError(f"Recorded mode is {recorded_mode!r}; replay with --evaluation-mode {recorded_mode}")
    layout = task.generate_layout(
        PlacementContext.from_configs(scene_config, robot_config),
        seed,
    )

    print(
        f"[replay] creating RoboMetricXEnv for {episode_name} seed={seed}",
        flush=True,
    )
    env = create_env(
        robot_config=robot_config,
        scene_config=scene_config,
        simulation_config=sim_config,
        environment_config=environment_config,
        recording_config=None,
        task=task,
        layouts=(layout,),
        device=args.device,
        num_envs=1,
    )
    handler = HDF5DatasetFileHandler()
    handler.open(str(dataset_path))
    try:
        episode_data = handler.load_episode(episode_name, env.device)
        if episode_data is None:
            raise RuntimeError(f"episode disappeared from dataset: {episode_name}")
        initial_state = episode_data.get_initial_state()
        actions = episode_data.data.get("actions")
        if initial_state is None:
            raise ValueError("episode must contain initial_state")
        if actions is None:
            if recorded_steps != 0:
                raise ValueError("episode has no actions")
            hold = env.hold_action()
            actions = hold.new_empty((0, hold.shape[1]))
        from robometricx.tasks.common.evaluation import AnswerGoal

        answers = {}
        stored_answers = episode_data.data.get("metadata", {}).get("answers")
        if isinstance(task.goal, AnswerGoal) and stored_answers is not None:
            fields = task.goal.answer_fields()
            answers = dict(zip(fields, stored_answers.reshape(-1, len(fields))[-1].tolist(), strict=True))
        result = EpisodeReplayRunner(env).run(
            RecordedEpisode(
                episode_name=episode_name,
                seed=seed,
                layout=layout,
                initial_state=initial_state,
                actions=actions,
                recorded_steps=recorded_steps,
                recorded_success=recorded_success,
                answers=answers,
                success_verification_mask=recorded_success_verification_mask(
                    episode_data.data, actions,
                ),
            )
        )
        print(
            f"episode={result.episode_name} seed={result.seed} "
            f"layout_matches={result.layout_matches} "
            f"steps={result.replayed_steps}/{result.recorded_steps} "
            f"recorded_success={result.recorded_success} "
            f"replayed_success={result.evaluation.success} "
            f"progress={result.evaluation.progress:.3f} "
            f"consistent={result.consistent}",
            flush=True,
        )
        for name, value in result.evaluation.metrics.items():
            print(f"metric {name}={value:.6f}", flush=True)
        for status in getattr(result.evaluation, "statuses", ()):
            print(
                f"object={status.object_name} placed={status.placed} "
                f"position={status.object_position_env_m} "
                f"target={status.target_position_env_m} "
                f"xy_error={status.position_error_m:.6f} "
                f"z_error={status.height_error_m:.6f} "
                f"upright_error={status.upright_error_rad:.6f}",
                flush=True,
            )
        if args.wait_for_close:
            env.sim.pause()
            print(
                "[replay] paused at the final episode state; "
                "close the Kit window to exit",
                flush=True,
            )
            while simulation_app.is_running():
                simulation_app.update()
        return 0 if result.consistent else 1
    finally:
        handler.close()
        env.close()


def _resolve_episode_name(
    episode_names: tuple[str, ...],
    requested: str | None,
) -> str:
    if requested is None:
        if len(episode_names) != 1:
            raise ValueError(
                "--episode-name is required when the dataset has multiple episodes"
            )
        return episode_names[0]
    candidates = (requested, f"demo_{requested}")
    for candidate in candidates:
        if candidate in episode_names:
            return candidate
    raise ValueError(f"unknown episode name: {requested!r}")


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = main()
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        try:
            simulation_app.close(exit_code=exit_code)
        except SystemExit:
            # Preserve the script's exit status if Isaac Sim exits during close.
            pass
    raise SystemExit(exit_code)
