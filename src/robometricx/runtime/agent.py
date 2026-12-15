"""Observations, Cartesian commands and feedback exchanged with a policy agent."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from torch import Tensor

from robometricx.skills.context import JointTrajectory
from robometricx.skills.models import Arm, Pose

from .episodes import TerminationReason


class CapabilityFailure(Exception):
    pass


class ModelConfigurationError(RuntimeError):
    pass


class InfrastructureFailure(RuntimeError):
    def __init__(
        self, message: str, *, retryable: bool,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after_s = retry_after_s


class EventSink(Protocol):
    def __call__(self, kind: str, **data: Any) -> None: ...


@dataclass(frozen=True)
class ArmObservation:
    joint_state: Tensor
    grasp_pose_env: Pose
    ee_body_pose_env: Pose
    gripper_open_fraction: float
    gripper_joint_positions: Mapping[str, float]


@dataclass(frozen=True)
class AgentObservation:
    images: Mapping[str, np.ndarray]
    arms: Mapping[Arm, ArmObservation]
    instruction: str
    step: int
    remaining_steps: int


@dataclass(frozen=True)
class EefActionSpec:
    robot_name: str
    joint_names: tuple[str, ...]
    base_positions_env_m: Mapping[Arm, tuple[float, float, float]]
    reach_m: float
    floor_z_env_m: float
    table_top_z_env_m: float
    max_aperture_m: float


@dataclass(frozen=True)
class EefCommand:
    grasp_targets_env: Mapping[Arm, Pose]
    gripper_targets: Mapping[Arm, float]


@dataclass(frozen=True)
class EefDoneCommand:
    pass


@dataclass(frozen=True)
class EefAnswerCommand:
    answers: Mapping[str, float]


@dataclass(frozen=True)
class EefStopCommand:
    reason: TerminationReason
    message: str


@dataclass(frozen=True)
class ToolFeedback:
    message: str
    status: Literal["accepted", "rejected", "invalid"]


class MotionRejected(Exception):
    def __init__(self, feedback: ToolFeedback) -> None:
        self.feedback = feedback
        super().__init__(feedback.message)


class EefAgent(Protocol):
    @property
    def calls(self) -> int: ...

    def reset(self) -> None: ...

    def observe(self, observation: AgentObservation) -> None: ...

    def act(self) -> EefCommand | EefDoneCommand | EefAnswerCommand | EefStopCommand: ...

    def feedback(self, feedback: ToolFeedback) -> None: ...


class ObservationAdapter(Protocol):
    def read(
        self, observation: Mapping[str, Tensor], instruction: str,
        decision_step: int, remaining_steps: int,
    ) -> AgentObservation: ...


class EefPlanner(Protocol):
    def plan(
        self, command: EefCommand, observation: AgentObservation,
        gripper_goals: Mapping[Arm, float],
    ) -> tuple[JointTrajectory, ToolFeedback]: ...
