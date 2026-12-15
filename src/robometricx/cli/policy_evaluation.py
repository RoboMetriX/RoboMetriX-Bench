"""Run policy episodes and persist benchmark results."""

from __future__ import annotations

import argparse
import json
import logging
import signal
from contextlib import ExitStack, closing
from pathlib import Path
from typing import TYPE_CHECKING

from robometricx.cli.simulation import (
    nonnegative_int,
    positive_int,
    run_simulation,
)
from robometricx.config.loader import load_config
from robometricx.config.models.policy import DirectEefConfig
from robometricx.config.models.recording import RecordingConfig
from robometricx.runtime.scheduler import BenchmarkScheduler
from robometricx.runtime.result_files import write_json
from robometricx.runtime.task_run import TaskRun
from robometricx.tasks.common.layout import TaskLayout

if TYPE_CHECKING:
    from robometricx.isaaclab.runtime.environment import RoboMetricXEnv
    from robometricx.runtime.agent_rollout import AgentRolloutRunner

LOGGER = logging.getLogger("robometricx.cli.policy_evaluation")


def add_evaluation_arguments(parser: argparse.ArgumentParser, project_root: Path) -> None:
    parser.add_argument(
        "--policy-config", type=Path,
        default=project_root / "configs/policies/direct_eef.yml",
    )
    parser.add_argument("--model", help="Override the model in the policy profile.")
    parser.add_argument("--reasoning-effort", help="Override the model's reasoning effort.")
    parser.add_argument("--max-llm-calls", type=nonnegative_int, help="Model call limit per episode.")
    parser.add_argument("--timeout-s", type=float, help="Override the model request timeout in seconds.")
    parser.add_argument("--episodes", type=positive_int, default=1)
    parser.add_argument("--base-seed", type=nonnegative_int, default=100)
    parser.add_argument("--max-steps", type=positive_int, help="Override the task's control-step limit.")
    parser.add_argument(
        "--record", action="store_true",
        help="Also save joint states/actions to episodes.hdf5.",
    )
    parser.add_argument(
        "--record-camera-observations", action="store_true",
        help="Also record RGB-D in HDF5; implies --record.",
    )


def evaluation_policy(args: argparse.Namespace) -> DirectEefConfig:
    config = load_config(args.policy_config, DirectEefConfig)
    settings = config.model_dump()
    if args.model is not None and args.model != config.model:
        settings.update(model=args.model, pricing=None)
    if args.reasoning_effort is not None:
        settings["reasoning_effort"] = args.reasoning_effort
    if args.max_llm_calls is not None:
        settings["max_llm_calls"] = args.max_llm_calls
    if args.timeout_s is not None:
        settings["timeout_s"] = args.timeout_s
    return DirectEefConfig.model_validate(settings)


class PolicyEvaluation:
    def __init__(
        self, args: argparse.Namespace, project_root: Path, config: DirectEefConfig,
    ) -> None:
        self._args = args
        self._project_root = project_root
        self._config = config
        args.output_dir = args.output_dir.resolve()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        self._report_path = args.output_dir / "results.json"
        self._report = {
            "status": "running",
            "policy": config.model_dump(mode="json"),
            "task": args.task,
            "num_envs": args.num_envs,
            "requested_episodes": args.episodes,
            "base_seed": args.base_seed,
        }

    def run(self) -> int:
        self._save_report()
        try:
            exit_code = run_simulation(self._args, self._project_root, self._evaluate)
            if exit_code != 0 and self._report["status"] == "running":
                self._report.update(status="error", error="Evaluation failed; see the client/server logs.")
            return exit_code
        except Exception as error:
            self._report.update(status="error", error=str(error))
            raise
        except KeyboardInterrupt:
            self._report.update(status="cancelled")
            raise
        finally:
            self._save_report()

    def _evaluate(self, run: TaskRun) -> int:
        from robometricx.runtime.agent import ModelConfigurationError

        def interrupt(signum: int, frame: object) -> None:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            raise KeyboardInterrupt

        previous_handlers = {
            sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            return self._run_episodes(run)
        except BaseException as error:
            self._report.update(
                status="cancelled" if isinstance(error, KeyboardInterrupt) else "error",
                error=str(error),
            )
            if isinstance(error, ModelConfigurationError):
                self._report["configuration_error"] = str(error)
            raise
        finally:
            # Isaac may terminate the process in app.close().
            self._save_report()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)

    def _run_episodes(self, run: TaskRun) -> int:
        args = self._args
        max_steps = run.task.config.max_steps if args.max_steps is None else args.max_steps
        self._report["max_steps"] = max_steps
        self._report["evaluation_mode"] = run.task.config.evaluation.mode.value
        layouts = None
        if args.layouts is not None:
            stored = json.loads(args.layouts.read_text())
            layouts = {seed: TaskLayout.model_validate(stored[str(seed)])
                       for seed in range(args.base_seed, args.base_seed + args.episodes)}
        specs = run.episode_specs(
            base_seed=args.base_seed, episodes=args.episodes, max_steps=max_steps, layouts=layouts,
        )
        self._report["environment"] = {
            "robot": run.robot.model_dump(mode="json"),
            "scene": run.scene.model_dump(mode="json"),
            "simulation": run.simulation.model_dump(mode="json"),
            "environment": run.environment.model_dump(mode="json"),
            "task": run.task.config.model_dump(mode="json"),
        }
        recording = (
            RecordingConfig(
                output_dir=args.output_dir, dataset_name="episodes",
                export_mode="all",
                overwrite_existing=True,
                record_camera_observations=args.record_camera_observations,
            )
            if args.record or args.record_camera_observations else None
        )
        with ExitStack() as stack:
            env = stack.enter_context(
                run.open_environment(specs, num_envs=args.num_envs, recording=recording),
            )
            runner = self._create_runner(stack, env, run)
            try:
                result = BenchmarkScheduler(specs).run(runner)
            finally:
                self._report["inference_calls"] = runner.inference_calls
                episodes = []
                for spec in specs:
                    if spec.episode_id not in runner.episode_statistics:
                        continue
                    episode = {
                        "episode_id": spec.episode_id,
                        "seed": spec.seed,
                        "instruction": run.task.instruction_for_layout(spec.layout),
                        "evaluation_mode": run.task.config.evaluation.mode.value,
                        "layout": spec.layout.model_dump(mode="json"),
                        **runner.episode_statistics[spec.episode_id],
                    }
                    item = runner.results.get(spec.episode_id)
                    if item is not None:
                        episode.update(
                            success=item.success, progress=item.evaluation.progress,
                            metrics=dict(item.evaluation.metrics),
                            hard_constraints={name: dict(indicators) for name, indicators
                                              in item.evaluation.hard_constraints.items()},
                            failure_reason=item.evaluation.failure_reason,
                            termination=item.termination.reason.value,
                            termination_message=item.termination.message,
                            steps=item.steps, verification_steps=item.verification_steps,
                        )
                    episodes.append(episode)
                self._report["episodes"] = episodes
        success_count = sum(item["success"] for item in episodes)
        self._report.update(
            status="completed", batch_count=result.batch_count,
            success_count=success_count, success_rate=success_count / len(episodes),
        )
        LOGGER.info("success=%d/%d results=%s", success_count, len(episodes), self._report_path)
        for episode in episodes:
            LOGGER.info(
                "episode=%s wall_time=%.3fs usage=%s cost=%s",
                episode["episode_id"], episode["wall_time_s"],
                json.dumps(episode["usage"]), json.dumps(episode["cost"]),
            )
        return 0

    def _create_runner(
        self, stack: ExitStack, env: RoboMetricXEnv, run: TaskRun,
    ) -> AgentRolloutRunner:
        from robometricx.policies.direct_eef.client import ModelClient
        from robometricx.policies.direct_eef.policy import EefAgentPolicy
        from robometricx.isaaclab.runtime.command_adapter import build_command_action_layout
        from robometricx.isaaclab.runtime.eef_planner import EefMotionPlanner
        from robometricx.isaaclab.runtime.policy_observation import EefObservationAdapter, eef_action_spec
        from robometricx.runtime.agent_recording import AgentRecorder
        from robometricx.runtime.agent_rollout import AgentRolloutRunner
        from robometricx.skills.executor import CommandExecutor
        from robometricx.tasks.common.evaluation import AnswerGoal

        config = self._config
        recorder = stack.enter_context(closing(AgentRecorder(
            self._args.output_dir / "agent", config.api_key.get_secret_value(), config.pricing,
        )))
        layout = build_command_action_layout(env, robot_config=run.robot)
        agent = EefAgentPolicy(
            action_spec=eef_action_spec(run.robot, run.scene), config=config,
            client=ModelClient(config, recorder.emit), emit=recorder.emit,
            answer_schema=run.task.goal.answer_schema() if isinstance(run.task.goal, AnswerGoal) else {},
            collision_notes=run.task.config.eef_collision_notes,
        )
        return AgentRolloutRunner(
            env, agent, EefObservationAdapter(run.robot, config.camera_map),
            EefMotionPlanner(env, run, layout, recorder.emit, config.planning_mode),
            CommandExecutor(env, layout), recorder,
            metadata={
                "control_dt_s": float(env.step_dt),
                "configuration": config.model_dump(mode="json"),
                "robot": run.robot.model_dump(mode="json"),
                "scene": run.scene.model_dump(mode="json"),
                "action_layout": {arm: list(layout.arm_range(arm)) for arm in ("left", "right")},
            },
        )

    def _save_report(self) -> None:
        write_json(self._report_path, self._report)
