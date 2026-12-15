"""Stateful event terms used by RoboMetricX environments."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Any

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import EventTermCfg, ManagerTermBase

from robometricx.tasks.common.articulated_object import JointFrictionConfig
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.task import Task


def configure_joint_friction(
    env: ManagerBasedEnv, env_ids: Sequence[int] | torch.Tensor | None,
    joint_friction: dict[str, dict[str, JointFrictionConfig]],
) -> None:
    """Apply joint resistance; startup passes None to configure every environment."""
    for asset_name, joints in joint_friction.items():
        articulation = env.scene[asset_name]
        for joint_name, friction in joints.items():
            joint_ids, joint_names = articulation.find_joints(joint_name)
            if joint_names != [joint_name]:
                raise ValueError(f'Joint {joint_name!r} must resolve exactly once in {asset_name!r}')
            friction_values = torch.tensor(
                [friction.static_friction, friction.dynamic_friction, friction.viscous_friction],
                dtype=torch.float32, device=env.device,
            )[:, None, None].expand(3, len(resolve_env_ids(env_ids, env.num_envs)), len(joint_ids)).contiguous()
            articulation.write_joint_friction_coefficient_to_sim_index(
                joint_ids=joint_ids, env_ids=env_ids,
                joint_friction_coeff=friction_values[0],
                joint_dynamic_friction_coeff=friction_values[1],
                joint_viscous_friction_coeff=friction_values[2],
            )


class ResetTaskLayout(ManagerTermBase):
    """Restore each environment's immutable initial task layout."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._task: Task = cfg.params["task"]
        self._layouts: tuple[TaskLayout, ...] = cfg.params["layouts"]
        self._context: PlacementContext = cfg.params["context"]
        if len(self._layouts) != env.num_envs:
            raise ValueError(
                f"expected {env.num_envs} task layouts, got {len(self._layouts)}"
            )
        self._asset_names = tuple(self._layouts[0].assets)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: Sequence[int] | torch.Tensor | slice | None,
        task: Task,
        layouts: Sequence[TaskLayout],
        context: PlacementContext,
    ) -> None:
        del task, layouts, context
        resolved_env_ids = resolve_env_ids(env_ids, env.num_envs)
        if not resolved_env_ids:
            return
        selected_layouts = [self._layouts[env_id] for env_id in resolved_env_ids]
        self._write_layouts(env, resolved_env_ids, selected_layouts)

    @property
    def layouts(self) -> tuple[TaskLayout, ...]:
        return self._layouts

    def assign_layouts(
        self,
        env_ids: Sequence[int] | torch.Tensor | slice | None,
        layouts: Sequence[TaskLayout],
    ) -> None:
        """Assign validated layouts to the next reset of selected environments."""

        resolved_env_ids = resolve_env_ids(env_ids, self.num_envs)
        resolved_layouts = tuple(layouts)
        if len(resolved_layouts) == 1 and len(resolved_env_ids) > 1:
            resolved_layouts *= len(resolved_env_ids)
        if len(resolved_layouts) != len(resolved_env_ids):
            raise ValueError(
                "task_layouts must contain one layout or one per selected "
                f"environment ({len(resolved_env_ids)}); got {len(resolved_layouts)}"
            )
        for layout in resolved_layouts:
            self._task.validate_layout(self._context, layout)
        updated = list(self._layouts)
        for env_id, layout in zip(
            resolved_env_ids,
            resolved_layouts,
            strict=True,
        ):
            updated[env_id] = layout
        self._layouts = tuple(updated)

    def episode_info(
        self,
        env_ids: Sequence[int] | torch.Tensor | slice | None,
    ) -> dict[str, Any]:
        """Return metadata for the environments affected by the latest reset."""

        resolved_env_ids = resolve_env_ids(env_ids, self.num_envs)
        return {
            "env_ids": tuple(resolved_env_ids),
            "task_id": self._task.task_id,
            "instruction": self._task.instruction,
            "evaluation_mode": self._task.config.evaluation.mode.value,
            "instructions": tuple(self.instruction(env_id) for env_id in resolved_env_ids),
            "layout_seeds": tuple(
                self._layouts[env_id].seed for env_id in resolved_env_ids
            ),
        }

    def instruction(self, env_id: int) -> str:
        return self._task.instruction_for_layout(self._layouts[env_id])

    def parameter_values(self, names: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(layout.parameters[name] for name in names) for layout in self._layouts)

    def _write_layouts(
        self,
        env: ManagerBasedEnv,
        env_ids: Sequence[int],
        layouts: list[TaskLayout],
    ) -> None:
        env_id_tensor = torch.tensor(env_ids, device=env.device, dtype=torch.long)
        origins = env.scene.env_origins[env_id_tensor]

        for asset_name in self._asset_names:
            root_poses = torch.tensor(
                [
                    (
                        *layout.assets[asset_name].position_m,
                        *layout.assets[asset_name].orientation_xyzw,
                    )
                    for layout in layouts
                ],
                device=env.device,
                dtype=origins.dtype,
            )
            root_poses[:, :3] += origins
            env.scene[asset_name].write_root_pose_to_sim_index(
                root_pose=root_poses,
                env_ids=env_id_tensor,
            )
            if asset_name in layouts[0].joint_state:
                asset = env.scene[asset_name]
                joint_names = tuple(layouts[0].joint_state[asset_name])
                joint_ids, _ = asset.find_joints(list(joint_names), preserve_order=True)
                joint_state = torch.tensor(
                    [[layout.joint_state[asset_name][name] for name in joint_names] for layout in layouts],
                    device=env.device, dtype=torch.float32,
                )
                asset.write_joint_state_to_sim_index(
                    position=joint_state, velocity=torch.zeros_like(joint_state),
                    joint_ids=joint_ids, env_ids=env_id_tensor,
                )


def prepare_rtx_reset_frame(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
) -> None:
    """Publish reset poses and clear DLSS history before the first camera frame.

    Isaac Sim 6.0 requires a native PhysX update to publish tensor poses to
    Fabric/RTX. It runs PhysX callbacks without advancing Isaac Lab's step count.
    """

    del env_ids
    if not env.has_rtx_sensors:
        return

    if env.cfg.sim.use_fabric:
        import omni.physx

        omni.physx.get_physx_interface().update_simulation(env.physics_dt, 0.0)
    env.sim.set_setting("/rtx-transient/post/dlss/forceParamReset", True)


def resolve_env_ids(
    env_ids: Sequence[int] | torch.Tensor | slice | None,
    num_envs: int,
) -> tuple[int, ...]:
    """Resolve and validate environment indices."""

    if env_ids is None:
        return tuple(range(num_envs))
    if isinstance(env_ids, slice):
        return tuple(range(num_envs)[env_ids])
    if isinstance(env_ids, torch.Tensor):
        if env_ids.ndim != 1:
            raise ValueError("env_ids must be a one-dimensional sequence")
        values = env_ids.tolist()
    else:
        try:
            values = list(env_ids)
        except TypeError as error:
            raise TypeError("env_ids must be a one-dimensional sequence") from error

    resolved_values: list[int] = []
    for env_id in values:
        if isinstance(env_id, bool):
            raise TypeError("env_ids must contain only integers")
        try:
            resolved_values.append(operator.index(env_id))
        except TypeError as error:
            raise TypeError("env_ids must contain only integers") from error
    resolved = tuple(resolved_values)

    if any(env_id < 0 or env_id >= num_envs for env_id in resolved):
        raise IndexError(f"environment ids must be in [0, {num_envs})")
    if len(resolved) != len(set(resolved)):
        raise ValueError("env_ids must not contain duplicates")
    return resolved


__all__ = ["ResetTaskLayout", "prepare_rtx_reset_frame", "resolve_env_ids"]
