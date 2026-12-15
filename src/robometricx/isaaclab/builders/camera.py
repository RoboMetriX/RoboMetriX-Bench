"""Convert pure camera configuration into a native Isaac Lab camera cfg."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg

from robometricx.config.base import CameraConvention
from robometricx.config.models.camera import CameraConfig


def build_camera_cfg(
    config: CameraConfig,
    *,
    prim_path: str,
    position_m: tuple[float, float, float],
    orientation_xyzw: tuple[float, float, float, float],
    convention: CameraConvention,
) -> CameraCfg:
    return CameraCfg(
        prim_path=prim_path,
        update_period=config.update_period_s,
        width=config.width,
        height=config.height,
        data_types=list(config.data_types),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=config.focal_length_mm / 10.0,
            horizontal_aperture=config.horizontal_aperture_mm / 10.0,
            vertical_aperture=config.vertical_aperture_mm / 10.0,
            clipping_range=config.clipping_range_m,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=position_m,
            rot=orientation_xyzw,
            convention=convention,
        ),
    )


__all__ = ["build_camera_cfg"]
