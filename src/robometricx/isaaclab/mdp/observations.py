"""Observation terms used by the RoboMetricX Observation Manager."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.utils.io_descriptors import (
    GenericObservationIODescriptor,
    generic_io_descriptor,
    record_dtype,
    record_joint_names,
    record_shape,
)
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import Camera


def _record_camera_metadata(
    output: torch.Tensor,
    descriptor: GenericObservationIODescriptor,
    *,
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    data_type: str,
) -> None:
    sensor: Camera = env.scene.sensors[sensor_cfg.name]
    descriptor.shape = tuple(output.shape[1:])
    descriptor.dtype = str(output.dtype)
    descriptor.extras = {
        "camera_name": sensor_cfg.name,
        "data_type": data_type,
        "layout": "HWC",
        "width": sensor.cfg.width,
        "height": sensor.cfg.height,
        "intrinsic_matrix_px": sensor.data.intrinsic_matrices.torch[0]
        .detach()
        .cpu()
        .reshape(-1)
        .tolist(),
        "clipping_range_m": list(sensor.cfg.spawn.clipping_range),
    }


@generic_io_descriptor(
    observation_type="CameraImage",
    on_inspect=_record_camera_metadata,
)
def camera_image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    data_type: str,
) -> torch.Tensor:
    """Return an unmodified camera output tensor in HWC layout."""

    sensor: Camera = env.scene.sensors[sensor_cfg.name]
    return sensor.data.output[data_type].torch


@generic_io_descriptor(
    observation_type="GripperJointState",
    on_inspect=[record_joint_names, record_dtype, record_shape],
    units="rad or m, joint-dependent",
)
def gripper_joint_pos(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return actual parallel-gripper joint positions."""

    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_pos.torch[:, asset_cfg.joint_ids]


def _record_batch_shape(
    output: torch.Tensor,
    descriptor: GenericObservationIODescriptor,
    **_: object,
) -> None:
    descriptor.shape = tuple(output.shape[1:])
    descriptor.dtype = str(output.dtype)


@generic_io_descriptor(
    observation_type="RobotBodyPose",
    on_inspect=_record_batch_shape,
    units="m, unit quaternion xyzw",
)
def body_pose_env(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return one robot body pose in the environment frame as XYZ + XYZW."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_id, = asset_cfg.body_ids
    return torch.cat((
        asset.data.body_pos_w.torch[:, body_id] - env.scene.env_origins,
        asset.data.body_quat_w.torch[:, body_id],
    ), dim=-1)


@generic_io_descriptor(
    observation_type="RigidObjectPosition",
    on_inspect=_record_batch_shape,
    units="m",
)
def rigid_object_root_pos(
    env: ManagerBasedEnv,
    asset_cfgs: Sequence[SceneEntityCfg],
) -> torch.Tensor:
    """Return ordered task-object positions in local environment frames."""

    return torch.stack(
        tuple(
            env.scene[cfg.name].data.root_pos_w.torch - env.scene.env_origins
            for cfg in asset_cfgs
        ),
        dim=1,
    )


@generic_io_descriptor(
    observation_type="RigidObjectOrientation",
    on_inspect=_record_batch_shape,
    units="unit quaternion xyzw",
)
def rigid_object_root_quat(
    env: ManagerBasedEnv,
    asset_cfgs: Sequence[SceneEntityCfg],
) -> torch.Tensor:
    """Return ordered task-object root orientations as XYZW quaternions."""

    return torch.stack(
        tuple(
            env.scene[cfg.name].data.root_quat_w.torch
            for cfg in asset_cfgs
        ),
        dim=1,
    )


@generic_io_descriptor(observation_type="ObjectContactForce", on_inspect=_record_batch_shape, units="N")
def object_contact_forces(env: ManagerBasedEnv, sensor_cfgs: Sequence[SceneEntityCfg]) -> torch.Tensor:
    """Return ordered per-partner contact forces averaged over one control step."""
    return torch.stack(tuple(
        env.scene.sensors[cfg.name].data.force_matrix_w_history.torch[:, :, 0].mean(dim=1)
        for cfg in sensor_cfgs
    ), dim=1)


@generic_io_descriptor(
    observation_type="FixedTaskTargetPosition",
    on_inspect=_record_batch_shape,
    units="m",
)
def fixed_positions(
    env: ManagerBasedEnv,
    positions_m: Sequence[Sequence[float]],
) -> torch.Tensor:
    """Broadcast fixed environment-local reference positions to all environments."""

    values = torch.as_tensor(
        positions_m,
        device=env.device,
        dtype=torch.float32,
    )
    return values.unsqueeze(0).expand(env.num_envs, -1, -1)


@generic_io_descriptor(observation_type='ArticulationJointPosition', on_inspect=_record_batch_shape, units='m')
def articulation_joint_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Read joint truth exclusively for task evaluation."""
    return env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids]


@generic_io_descriptor(observation_type='EpisodeGoalParameter', on_inspect=_record_batch_shape, units='task-defined')
def layout_parameters(env: ManagerBasedEnv, parameter_names: tuple[str, ...], dtype: torch.dtype) -> torch.Tensor:
    """Read current episode targets from the layout reset term for evaluation."""
    reset = env.event_manager.get_term_cfg('task_layout').func
    return torch.tensor(reset.parameter_values(parameter_names), device=env.device, dtype=dtype)


__all__ = [
    "articulation_joint_pos",
    "body_pose_env",
    "camera_image",
    "fixed_positions",
    "gripper_joint_pos",
    "layout_parameters",
    "object_contact_forces",
    "rigid_object_root_pos",
    "rigid_object_root_quat",
]
