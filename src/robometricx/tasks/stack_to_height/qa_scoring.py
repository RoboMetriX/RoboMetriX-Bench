"""Tolerance configuration for block-height questions."""

from robometricx.config.base import FrozenModel, PositiveFloat


class StackHeightQAConfig(FrozenModel):
    height_tolerance_m: PositiveFloat
