"""Run agent decisions and planned trajectories through the common episode driver."""

import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from robometricx.skills.context import JointTrajectory
from robometricx.skills.executor import CommandExecutor
from robometricx.skills.models import Arm

from .agent import (
    CapabilityFailure, EefAgent, EefAnswerCommand, EefDoneCommand, EefPlanner, InfrastructureFailure,
    EefStopCommand, ModelConfigurationError, MotionRejected, ObservationAdapter, ToolFeedback,
)
from .agent_recording import AgentRecorder
from .driver import EpisodeDriver
from .episodes import EpisodeResult, EpisodeState, EpisodeTermination, TerminationReason
from .policy import PolicyEnvironment, policy_observation
from .recording import StepSemantics


class AgentRolloutRunner:
    def __init__(
        self, env: PolicyEnvironment, agent: EefAgent, adapter: ObservationAdapter,
        planner: EefPlanner, executor: CommandExecutor, recorder: AgentRecorder,
        metadata: Mapping[str, Any],
    ) -> None:
        self._env = env
        self._agent = agent
        self._adapter = adapter
        self._planner = planner
        self._executor = executor
        self._recorder = recorder
        self._metadata = metadata
        self._driver = EpisodeDriver(env)
        self.inference_calls = 0
        self.results: dict[str, EpisodeResult] = {}

    @property
    def episode_statistics(self) -> Mapping[str, dict[str, Any]]:
        return self._recorder.statistics

    @property
    def num_envs(self) -> int:
        return self._env.num_envs

    def run_batch(self, states: Sequence[EpisodeState]) -> Mapping[str, EpisodeResult]:
        started = time.monotonic()
        try:
            return self._run_batch(states, started)
        except BaseException:
            self._driver.abort()
            raise
        finally:
            self.inference_calls += self._agent.calls
            self._executor.reset((0,))
            self._recorder.close()

    def _run_batch(self, states: Sequence[EpisodeState], started: float) -> Mapping[str, EpisodeResult]:
        state, = states
        self._agent.reset()
        snapshot = self._driver.start(states)
        instruction = self._env.episode_instruction(0)
        self._recorder.start(state.spec.episode_id, {
            **self._metadata, "instruction": instruction,
            "seed": state.spec.seed, "max_steps": state.spec.max_steps,
            "evaluation_mode": self._env.task.config.evaluation.mode.value,
        }, started)
        decision_step = 0
        observation = self._adapter.read(
            policy_observation(snapshot.observation), instruction, decision_step, state.spec.max_steps,
        )
        self._recorder.record_observation("observation", observation, control_step=0)
        gripper_goals: dict[Arm, float] = {}
        hold_action = self._env.hold_action()
        success_verification_mask = torch.zeros_like(snapshot.active_mask)
        while self._driver.is_active:
            self._agent.observe(observation)
            try:
                while True:
                    command = self._agent.act()
                    if isinstance(command, EefStopCommand):
                        self._recorder.emit("policy_stop", reason=command.message)
                        self._driver.step(
                            hold_action, success_verification_mask=success_verification_mask,
                            terminations={0: EpisodeTermination(command.reason, message=command.message)},
                        )
                        break
                    if isinstance(command, EefAnswerCommand):
                        self._driver.submit_answers(0, command.answers)
                        self._agent.feedback(ToolFeedback("Final answers submitted.", "accepted"))
                        self._recorder.emit("answers_submitted", answers=dict(command.answers))
                        snapshot = self._driver.step(
                            hold_action, success_verification_mask=success_verification_mask,
                            terminations={0: EpisodeTermination(TerminationReason.ANSWER)},
                        )
                        break
                    if isinstance(command, EefDoneCommand):
                        trajectory = JointTrajectory(hold_action.expand(
                            self._env.task.config.success_stability_steps, -1,
                        ).clone())
                        self._driver.begin_verification((0,), EpisodeTermination(TerminationReason.DONE))
                        feedback = ToolFeedback(
                            "Acknowledged done.",
                            "accepted",
                        )
                        semantics = StepSemantics("verification", "verify_success", None)
                        break
                    try:
                        trajectory, feedback = self._planner.plan(command, observation, gripper_goals)
                    except MotionRejected as error:
                        self._agent.feedback(error.feedback)
                        continue
                    gripper_goals.update(command.gripper_targets)
                    semantics = StepSemantics("agent", "agent_move_eef", None)
                    break
                if not self._driver.is_active:
                    break
                self._agent.feedback(feedback)
                self._executor.begin_trajectory(0, trajectory, semantics.command_label)
                decision_step += 1
            except CapabilityFailure as error:
                self._recorder.emit("policy_stop", reason=str(error))
                self._driver.step(
                    hold_action, success_verification_mask=success_verification_mask,
                    terminations={0: EpisodeTermination(
                        TerminationReason.MODEL_ERROR, message=str(error),
                    )},
                )
                break
            except (InfrastructureFailure, ModelConfigurationError) as error:
                self._recorder.emit("policy_error", error=str(error))
                raise
            while self._driver.is_active:
                batch = self._executor.next_actions(snapshot.active_mask)
                snapshot = self._driver.step(
                    batch.action, success_verification_mask=success_verification_mask,
                    semantic_events={0: semantics},
                )
                hold_action = batch.action.clone()
                control_step = int(snapshot.step_counts[0].item())
                observation = self._adapter.read(
                    policy_observation(snapshot.observation), instruction,
                    decision_step, max(0, state.spec.max_steps - control_step),
                )
                execution_complete = bool(batch.completed_after_step[0])
                self._recorder.record_observation(
                    "step", observation, control_step=control_step,
                    action=batch.action[0].detach().cpu().tolist(),
                    execution_complete=execution_complete,
                )
                if execution_complete:
                    break
        results = self._driver.results
        self.results.update(results)
        self._recorder.finish_episode(results[state.spec.episode_id])
        return results
