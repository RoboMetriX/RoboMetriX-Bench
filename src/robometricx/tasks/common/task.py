"""A resolved tabletop task composes object data, layout, a goal, and an expert."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Self

from pydantic import model_validator

from torch import Tensor

from robometricx.config.base import ConfigReference, FrozenModel, Name, PositiveInt
from robometricx.config.models.scene import SceneConfig
from robometricx.skills.context import GraspCandidate, SceneObject
from robometricx.skills.geometry import compose_pose
from robometricx.skills.manipulation_geometry import radial_approach_cost
from robometricx.skills.models import SkillRequest

from .articulated_object import (
    ArticulatedObjectAssetConfig,
    ArticulatedObjectMetadata,
    ArticulatedObjects,
)
from .evaluation import (
    BatchedEvaluatorObservation,
    EvaluationResult,
    EvaluatorObservation,
    FixedPositions,
    JointPositions,
    LayoutParameters,
    ObjectContactForces,
    ObjectOrientations,
    ObjectPositions,
    TaskGoal,
)
from .layout import TaskLayout
from .placement import (
    PlacementContext,
    TabletopLayoutConfig,
    generate_tabletop_layout,
    validate_tabletop_layout,
)
from .rigid_object import (
    RigidObjectAssetConfig,
    RigidObjectMetadata,
    RigidObjects,
)
from .visuals import TaskVisuals

if TYPE_CHECKING:
    from isaaclab.managers import ObservationTermCfg


DEFAULT_MAX_STEPS = 1200


class EvaluationMode(StrEnum):
    ORIGINAL = "original"
    VISUAL_ASSISTED = "visual_assisted"
    QA = "qa"


class EvaluationConfig(FrozenModel):
    mode: EvaluationMode


class TaskConfig(FrozenModel):
    """One task variant, including objects, layout, and success settings."""

    name: Name
    task: Name
    instructions: dict[EvaluationMode, Name]
    eef_collision_notes: Name
    evaluation: EvaluationConfig
    object_set: ConfigReference
    layout: TabletopLayoutConfig
    max_steps: PositiveInt = DEFAULT_MAX_STEPS
    success_stability_steps: PositiveInt = 10

    @model_validator(mode="after")
    def validate_evaluation_mode(self) -> Self:
        if self.evaluation.mode not in self.instructions:
            raise ValueError(f"Task {self.task!r} has no instruction for mode {self.evaluation.mode.value!r}")
        return self


@dataclass(frozen=True, slots=True)
class Task:
    task_id: str
    config: TaskConfig
    # Articulation tasks retain link geometry and state; rigid tasks use a single body.
    objects: RigidObjects | ArticulatedObjects
    goal: TaskGoal

    @property
    def instruction(self) -> str:
        return self.config.instructions[self.config.evaluation.mode]

    def expert(self, scene: SceneConfig, layout: TaskLayout) -> Iterator[SkillRequest]:
        """Yield this task's reference skill program for one episode."""
        raise NotImplementedError(f"{type(self).__name__} must implement expert()")

    def grasp_geometry_cost(
        self, candidate: GraspCandidate, source_object: SceneObject,
        arm_base_position_env_m: tuple[float, float, float],
    ) -> float:
        height_cost = max(
            0.0, -2.0 * candidate.tcp_pose_object.position_m[2] / source_object.size_m[2],
        )
        return radial_approach_cost(
            compose_pose(source_object.pose_env, candidate.tcp_pose_object),
            source_object.pose_env.position_m, candidate.approach_axis_tcp,
            arm_base_position_env_m,
        ) + height_cost

    @property
    def assets(self) -> Mapping[str, RigidObjectAssetConfig | ArticulatedObjectAssetConfig]:
        return self.objects.assets

    @property
    def metadata(self) -> Mapping[str, RigidObjectMetadata | ArticulatedObjectMetadata]:
        return self.objects.metadata

    def instruction_for_layout(self, layout: TaskLayout) -> str:
        """Return the static instruction when a task has no layout-specific values."""
        return self.instruction

    def visuals(self, context: PlacementContext, layout: TaskLayout) -> TaskVisuals:
        return TaskVisuals()

    def generate_layout(self, context: PlacementContext, seed: int) -> TaskLayout:
        return generate_tabletop_layout(
            task_id=self.task_id,
            context=context,
            asset_sizes_m=self.objects.sizes_m,
            fixed_asset_placements={},
            seed=seed,
            **self.config.layout.model_dump(),
        )

    def validate_layout(self, context: PlacementContext, layout: TaskLayout) -> None:
        settings = self.config.layout
        validate_tabletop_layout(
            task_id=self.task_id,
            context=context,
            layout=layout,
            asset_sizes_m=self.objects.sizes_m,
            spawn_clearance_m=settings.spawn_clearance_m,
            minimum_object_gap_m=settings.minimum_object_gap_m,
        )

    def validate_asset_layout(self, layout: TaskLayout) -> None:
        if layout.task_id != self.task_id:
            raise ValueError(f"layout task_id {layout.task_id!r} does not match {self.task_id!r}")
        if set(layout.assets) != set(self.assets):
            raise ValueError("layout assets do not match the task's object set")

    def load_layout(self, context: PlacementContext, path: Path) -> TaskLayout:
        layout = TaskLayout.load(path)
        self.validate_layout(context, layout)
        return layout

    def check_success(self, observation: BatchedEvaluatorObservation) -> Tensor:
        return self.goal.check_success(observation)

    def build_evaluator_terms(
        self, context: PlacementContext,
    ) -> dict[str, ObservationTermCfg]:
        """Import Isaac Lab only when constructing the simulation environment."""
        from isaaclab.managers import ObservationTermCfg, SceneEntityCfg

        from robometricx.isaaclab.mdp.observations import (
            articulation_joint_pos,
            fixed_positions,
            layout_parameters,
            object_contact_forces,
            rigid_object_root_pos,
            rigid_object_root_quat,
        )

        terms: dict[str, ObservationTermCfg] = {}
        for name, source in self.goal.observation_sources(context).items():
            match source:
                case ObjectPositions(object_names):
                    term = ObservationTermCfg(
                        func=rigid_object_root_pos,
                        params={"asset_cfgs": tuple(SceneEntityCfg(name) for name in object_names)},
                    )
                case ObjectOrientations(object_names):
                    term = ObservationTermCfg(
                        func=rigid_object_root_quat,
                        params={"asset_cfgs": tuple(SceneEntityCfg(name) for name in object_names)},
                    )
                case ObjectContactForces(object_names, _):
                    term = ObservationTermCfg(
                        func=object_contact_forces,
                        params={"sensor_cfgs": tuple(SceneEntityCfg(f"{name}_{index}_contact")
                                                     for index in range(len(object_names)))},
                    )
                case FixedPositions(positions_env_m):
                    term = ObservationTermCfg(
                        func=fixed_positions, params={"positions_m": positions_env_m},
                    )
                case JointPositions(asset_name, joint_names):
                    term = ObservationTermCfg(
                        func=articulation_joint_pos,
                        params={'asset_cfg': SceneEntityCfg(asset_name, joint_names=list(joint_names), preserve_order=True)},
                    )
                case LayoutParameters(parameter_names, dtype):
                    term = ObservationTermCfg(
                        func=layout_parameters, params={'parameter_names': parameter_names, 'dtype': dtype},
                    )
                case _:
                    raise TypeError(f"unsupported evaluator observation source: {source!r}")
            terms[name] = term
        return terms

    def evaluate(self, observation: EvaluatorObservation) -> EvaluationResult:
        result = self.goal.evaluate(observation)
        if self.config.evaluation.mode == EvaluationMode.QA:
            return result
        return replace(result, hard_constraints=self.check_hard_constraints(observation))

    def check_hard_constraints(self, observation: EvaluatorObservation) -> dict[str, dict[str, bool]]:
        raise NotImplementedError(f"{type(self).__name__} must implement check_hard_constraints()")

    def finalize_evaluation(self, result: EvaluationResult) -> EvaluationResult:
        return result

    def planning_collision_objects(self, scene_object: SceneObject) -> tuple[SceneObject, ...]:
        """Return custom parts for hollow geometry; solids use their collision hull."""
        return ()


__all__ = [
    "BatchedEvaluatorObservation", "EvaluationConfig", "EvaluationMode",
    "EvaluatorObservation", "Task", "TaskConfig",
]
