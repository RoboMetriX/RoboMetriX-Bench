"""Room, surfaces, cameras, and lighting configuration."""

from __future__ import annotations

from typing import Self

from pydantic import model_validator

from robometricx.config.base import (
    AssetReference,
    CameraConvention,
    ConfigReference,
    FrozenModel,
    NonNegativeFloat,
    NonNegativeInt,
    OptionalAssetReference,
    Position2,
    Position3,
    PositiveFloat,
    PositiveInt,
    Quaternion,
    UnitIntervalFloat,
    require_unit_quaternion,
)


class RoomConfig(FrozenModel):
    usd_path: AssetReference
    scale: PositiveFloat = 0.5


class SurfaceConfig(FrozenModel):
    position_m: Position3
    size_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    material_path: OptionalAssetReference
    uv_scale: tuple[PositiveFloat, PositiveFloat] = (1.0, 1.0)
    static_friction: NonNegativeFloat
    dynamic_friction: NonNegativeFloat
    restitution: UnitIntervalFloat


class ManipulationConfig(FrozenModel):
    lift_height_m: PositiveFloat
    collision_mesh_resolution_m: PositiveFloat
    planner_position_tolerance_m: PositiveFloat
    planner_orientation_tolerance_rad: PositiveFloat
    grasp_contact_force_threshold_n: PositiveFloat = 0.1
    grasp_contact_stability_steps: PositiveInt = 5
    place_approach_distance_m: PositiveFloat = 0.10
    retreat_distance_m: PositiveFloat = 0.06
    retreat_step_m: PositiveFloat = 0.02
    retreat_attempts: PositiveInt = 5
    planner_attempts: PositiveInt = 3
    placement_retries: NonNegativeInt = 2


class OverheadCameraConfig(FrozenModel):
    profile_path: ConfigReference
    stand_usd_path: AssetReference
    stand_position_xy_m: Position2
    stand_orientation_xyzw: Quaternion
    sensor_local_position_m: Position3
    sensor_local_orientation_xyzw: Quaternion
    convention: CameraConvention = "opengl"

    @model_validator(mode="after")
    def _validate_orientations(self) -> Self:
        require_unit_quaternion(
            self.stand_orientation_xyzw,
            "stand_orientation_xyzw",
        )
        require_unit_quaternion(
            self.sensor_local_orientation_xyzw,
            "sensor_local_orientation_xyzw",
        )
        return self


class LightingConfig(FrozenModel):
    texture_path: AssetReference
    intensity: NonNegativeFloat


class SceneConfig(FrozenModel):
    """Static scene description, excluding environment lifecycle settings."""

    room: RoomConfig
    table: SurfaceConfig
    manipulation: ManipulationConfig
    camera: OverheadCameraConfig
    lighting: LightingConfig

    @property
    def table_top_z_m(self) -> float:
        return self.table.position_m[2] + self.table.size_m[2] / 2.0
