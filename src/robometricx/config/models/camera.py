"""Camera optics, output, and coordinate configuration."""

from __future__ import annotations

from typing import Annotated, Self
from pydantic import Field, model_validator

from robometricx.config.base import (
    FrozenModel,
    Name,
    PositiveFloat,
    PositiveInt,
)


class CameraConfig(FrozenModel):
    """Reusable optical and output parameters for one camera model."""

    model: Name
    width: PositiveInt
    height: PositiveInt
    update_period_s: PositiveFloat
    data_types: Annotated[tuple[Name, ...], Field(min_length=1)]
    focal_length_mm: PositiveFloat
    horizontal_aperture_mm: PositiveFloat
    vertical_aperture_mm: PositiveFloat
    clipping_range_m: tuple[PositiveFloat, PositiveFloat]

    @model_validator(mode="after")
    def _validate_camera_parameters(self) -> Self:
        if len(self.data_types) != len(set(self.data_types)):
            raise ValueError("data_types contains duplicate names")

        near, far = self.clipping_range_m
        if near >= far:
            raise ValueError(
                "clipping_range_m far plane must be greater than near plane"
            )
        return self
