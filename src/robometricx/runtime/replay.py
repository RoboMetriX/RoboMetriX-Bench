"""Replay recorded actions from an exact initial state and re-evaluate them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from robometricx.tasks.common.evaluation import EvaluationResult
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.task import Task

from .evaluator import TaskEpisodeEvaluator


class ReplayEnvironment(Protocol):
    """Exact-state operations needed by :class:`EpisodeReplayRunner`."""

    num_envs: int
    device: str

    @property
    def task(self) -> Task: ...

    def hold_action(self) -> Tensor: ...

    def reset_to(
        self,
        state: Mapping[str, object],
        env_ids: Tensor,
        *,
        task_layouts: Sequence[TaskLayout],
        seed: int | None = None,
        is_relative: bool = False,
    ) -> tuple[object, dict]: ...

    def step(self, action: Tensor) -> tuple[object, dict]: ...


@dataclass(frozen=True, slots=True)
class RecordedEpisode:
    """One native Isaac Lab episode plus its deterministic identity."""

    episode_name: str
    seed: int
    layout: TaskLayout
    initial_state: Mapping[str, object]
    actions: Tensor # shape (steps, action_dim)
    recorded_steps: int
    recorded_success: bool
    success_verification_mask: Tensor  # shape (steps,), matching collection eligibility
    answers: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.episode_name:
            raise ValueError("episode_name must not be empty")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.layout.seed != self.seed:
            raise ValueError("layout seed must match the recorded episode seed")
        if not self.initial_state:
            raise ValueError("initial_state must not be empty")
        if self.actions.ndim != 2:
            raise ValueError("actions must have shape (steps, action_dim)")
        if self.recorded_steps < 0:
            raise ValueError("recorded_steps must be non-negative")
        if type(self.recorded_success) is not bool:
            raise TypeError("recorded_success must be a bool")
        if self.actions.shape[0] != self.recorded_steps:
            raise ValueError("actions must match the recorded step count")
        if self.success_verification_mask.shape != (self.recorded_steps,):
            raise ValueError("success_verification_mask must contain one value per action")
        if self.success_verification_mask.dtype != torch.bool:
            raise TypeError("success_verification_mask must use boolean values")
        if self.success_verification_mask.device != self.actions.device:
            raise ValueError("success_verification_mask and actions must share a device")


@dataclass(frozen=True, slots=True)
class EpisodeReplayResult:
    """Recorded-versus-replayed invariants and the fresh task evaluation."""

    episode_name: str
    seed: int
    layout_matches: bool
    recorded_steps: int
    replayed_steps: int
    recorded_success: bool
    evaluation: EvaluationResult

    @property
    def consistent(self) -> bool:
        return (
            self.layout_matches
            and self.replayed_steps == self.recorded_steps
            and self.evaluation.success == self.recorded_success
        )


class EpisodeReplayRunner:
    """Replay one episode through its last recorded frame, with recording disabled."""

    def __init__(self, env: ReplayEnvironment) -> None:
        self._env = env
        self._evaluator = TaskEpisodeEvaluator(
            env.task,
            num_envs=1,
            device=env.device,
        )

    def run(self, episode: RecordedEpisode) -> EpisodeReplayResult:
        env_ids = torch.tensor([0], dtype=torch.int32, device=self._env.device)
        observation, _ = self._env.reset_to(
            episode.initial_state,
            env_ids,
            task_layouts=(episode.layout,),
            seed=episode.seed,
            is_relative=True,
        )
        self._evaluator.reset(env_ids)

        replayed_steps = 0
        for action, eligible in zip(
            episode.actions, episode.success_verification_mask, strict=True,
        ):
            observation, _ = self._env.step(action.unsqueeze(0))
            self._evaluator.update(
                observation.get("evaluator"),
                eligible.reshape(1),
            )
            replayed_steps += 1

        if episode.answers:
            self._evaluator.submit_answers(0, episode.layout, episode.answers)
        evaluation = self._evaluator.finalize(
            env_ids,
            observation.get("evaluator"),
        )[0]
        return EpisodeReplayResult(
            episode_name=episode.episode_name,
            seed=episode.seed,
            layout_matches=initial_state_matches_layout(
                episode.initial_state,
                episode.layout,
            ),
            recorded_steps=episode.recorded_steps,
            replayed_steps=replayed_steps,
            recorded_success=episode.recorded_success,
            evaluation=evaluation,
        )


def recorded_success_verification_mask(
    data: Mapping[str, object], actions: Tensor,
) -> Tensor:
    """Derive collection eligibility from the recorded expert or policy skill labels."""
    if not len(actions):
        return torch.empty(0, dtype=torch.bool, device=actions.device)
    skill = data["semantic"]["skill"]
    # Policy rollouts have no skill events and verify every active frame.
    if not skill.any().item():
        return torch.ones(len(actions), dtype=torch.bool, device=actions.device)
    expected = torch.zeros(skill.shape[-1], dtype=skill.dtype, device=skill.device)
    raw = b"verification"
    expected[:len(raw)] = torch.tensor(tuple(raw), dtype=skill.dtype, device=skill.device)
    return (skill == expected).all(dim=-1)


def initial_state_matches_layout(
    initial_state: Mapping[str, object],
    layout: TaskLayout,
) -> bool:
    """Check exact recorded object poses against a regenerated task layout."""

    absolute_tolerance: float = 1.0e-5
    for object_name, placement in layout.assets.items():
        state_group = 'articulation' if object_name in layout.joint_state else 'rigid_object'
        state = initial_state[state_group][object_name]
        root_pose = state.get("root_pose")
        expected = root_pose.new_tensor(
            (*placement.position_m, *placement.orientation_xyzw)
        )
        actual = root_pose[0]
        if not torch.allclose(
            actual[:3],
            expected[:3],
            atol=absolute_tolerance,
            rtol=0.0,
        ):
            return False
        quaternion_matches = torch.allclose(
            actual[3:],
            expected[3:],
            atol=absolute_tolerance,
            rtol=0.0,
        ) or torch.allclose(
            actual[3:],
            -expected[3:],
            atol=absolute_tolerance,
            rtol=0.0,
        )
        if not quaternion_matches:
            return False
        if object_name in layout.joint_state:
            joint_state = state['joint_position']
            expected_joint_state = joint_state.new_tensor(tuple(layout.joint_state[object_name].values()))
            if not torch.allclose(joint_state[0], expected_joint_state, atol=absolute_tolerance, rtol=0.0):
                return False
    return True


__all__ = [
    "EpisodeReplayResult",
    "EpisodeReplayRunner",
    "RecordedEpisode",
    "ReplayEnvironment",
    "recorded_success_verification_mask",
]
